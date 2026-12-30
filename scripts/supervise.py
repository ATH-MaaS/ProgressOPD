#!/usr/bin/env python3
"""Serve a checkpoint with vLLM and run the evaluation harness against it RUNS times."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

STALL_MIN = 10
STALL_FAIL_MIN = 20
HARD_CAP_MIN = 180
DEAD_ANSWER_MAX = 0.05
MAX_RESTARTS = 10
READY_TIMEOUT_S = 1200
DEATH_MARKS = (b"EngineDeadError", b"EngineCore encountered a fatal error")

_direct = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def log(msg):
    print(f"[{time.strftime('%F %T')}][supervise] {msg}", flush=True)


def models(port):
    """Model ids served on `port`, or None when nothing answers."""
    try:
        with _direct.open(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
            return [m.get("id") for m in json.load(r).get("data", [])]
    except Exception:
        return None


def kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


class Engine:
    def __init__(self, argv, gpus, port, served, out):
        self.argv, self.port, self.served, self.out = argv, port, served, out
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
        self.proc, self.launches, self.restarts = None, 0, 0

    def start(self):
        self.vlog = self.out / ("vllm.log" if self.launches == 0 else f"vllm_r{self.launches}.log")
        self.launches += 1
        self.offset, self.tail, self.silent = 0, b"", 0
        with open(self.vlog, "wb") as f:
            self.proc = subprocess.Popen(self.argv, env=self.env, stdout=f, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)
        deadline = time.time() + READY_TIMEOUT_S
        while time.time() < deadline:
            if self.served in (models(self.port) or []):
                log(f"engine up on :{self.port} (log {self.vlog})")
                return True
            if self.proc.poll() is not None:
                break
            time.sleep(5)
        log(f"engine did not come up on :{self.port}; see {self.vlog}")
        self.stop()
        return False

    def stop(self):
        if self.proc is None:
            return
        kill_group(self.proc)
        for _ in range(12):
            try:
                os.killpg(self.proc.pid, 0)
            except (ProcessLookupError, PermissionError):
                break
            time.sleep(5)
        self.proc = None
        time.sleep(10)

    def dead(self):
        if self.proc.poll() is not None:
            return True
        try:
            with open(self.vlog, "rb") as f:
                f.seek(self.offset)
                chunk = f.read()
        except OSError:
            chunk = b""
        self.offset += len(chunk)
        seen, self.tail = self.tail + chunk, (self.tail + chunk)[-64:]
        if any(m in seen for m in DEATH_MARKS):
            return True
        self.silent = 0 if self.served in (models(self.port) or []) else self.silent + 1
        return self.silent >= 2

    def restart(self):
        self.restarts += 1
        if self.restarts > MAX_RESTARTS:
            log(f"engine died {self.restarts} times in this run; giving up")
            return False
        log(f"engine died (see {self.vlog}); relaunching in place (#{self.restarts} in this run) "
            "while the harness retries")
        self.stop()
        return self.start()


class Run:
    """One harness invocation and the `run_*` directory it creates under `out`."""

    def __init__(self, argv, workdir, out):
        self.out = out
        self.before = {p.name for p in out.glob("run_*")}
        self.log = out / f"harness_{time.strftime('%Y%m%d_%H%M%S')}.log"
        with open(self.log, "wb") as f:
            self.proc = subprocess.Popen(argv, cwd=workdir, stdout=f, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, start_new_session=True)

    def dir(self):
        new = sorted(p for p in self.out.glob("run_*") if p.name not in self.before)
        return new[-1] if new else None

    def answers(self):
        d = self.dir()
        f = d / "incremental.jsonl" if d else None
        if not f or not f.exists():
            return []
        out = []
        with open(f, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    out.append((json.loads(line).get("predicted_answer") or "").strip())
                except ValueError:
                    continue
        return out

    def progress(self):
        d = self.dir()
        rows = 0
        if d and (d / "incremental.jsonl").exists():
            with open(d / "incremental.jsonl", "rb") as fh:
                rows = sum(1 for line in fh if line.strip())
        return rows, self.log.stat().st_size

    def metrics(self):
        d = self.dir()
        found = sorted(d.glob("metrics_em*.json")) if d else []
        return found[-1] if found else None

    def void(self, why):
        d = self.dir()
        if d is None:
            log(f"no run directory to void ({why})")
            return
        d.rename(d.with_name(f"BAD_{why}_{d.name}"))
        log(f"voided {d.name} -> BAD_{why}_{d.name}")


def watch(run, engine, expected, cap_min):
    """('exit', rc) when the harness ended by itself, otherwise the reason it was stopped."""
    last_mark, last_change, started = None, time.time(), None
    while True:
        try:
            return "exit", run.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        if engine.dead():
            if not engine.restart():
                log("engine cannot be brought back; killing the harness")
                kill_group(run.proc)
                return "engine_lost", None
            last_change = time.time()
        if started is None and run.dir() is not None:
            started = time.time()
        mark = run.progress()
        rows = mark[0]
        if mark != last_mark:
            last_mark, last_change = mark, time.time()
        stalled = (time.time() - last_change) / 60
        finished = run.metrics() is not None or (expected and rows >= expected)
        if stalled >= STALL_MIN and finished:
            log(f"harness finished ({rows}/{expected}) but has not exited; killing it, keeping the run")
            kill_group(run.proc)
            return "exit", 0
        if stalled >= STALL_FAIL_MIN and not finished:
            log(f"harness stuck at {rows}/{expected} answers, nothing for {stalled:.0f} min; killing it")
            kill_group(run.proc)
            return "stuck", None
        if started is not None and (time.time() - started) / 60 >= cap_min:
            log(f"harness over the {cap_min:.0f} min cap at {rows}/{expected}; killing it")
            kill_group(run.proc)
            return "over_cap", None


def split_argv(argv):
    try:
        i = argv.index("--")
        j = argv.index("--", i + 1)
    except ValueError:
        sys.exit("usage: supervise.py [options] -- <vLLM argv> -- <harness argv>")
    return argv[:i], argv[i + 1:j], argv[j + 1:]


def main():
    opts, serve_argv, harness_argv = split_argv(sys.argv[1:])
    ap = argparse.ArgumentParser(usage="supervise.py [options] -- <vLLM argv> -- <harness argv>")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gpus", required=True, help="CUDA_VISIBLE_DEVICES of the engine")
    ap.add_argument("--served", required=True, help="--served-model-name of the engine")
    ap.add_argument("--out", type=Path, required=True, help="the harness's --output_dir")
    ap.add_argument("--workdir", required=True, help="working directory of the harness")
    ap.add_argument("--runs", type=int, default=4)
    ap.add_argument("--expected", type=int, default=0, help="number of items")
    a = ap.parse_args(opts)
    if not serve_argv or not harness_argv:
        sys.exit("supervise.py: empty vLLM or harness argv")
    a.out.mkdir(parents=True, exist_ok=True)
    cap_min = HARD_CAP_MIN * max(1.0, a.expected / 360)

    if models(a.port) is not None:
        log(f"something already answers on :{a.port}; set PORT to a free port")
        return 1
    engine = Engine(serve_argv, a.gpus, a.port, a.served, a.out)
    current = {"run": None}

    def on_signal(signum, _frame):
        log(f"signal {signum}: stopping the harness and the engine")
        if current["run"] is not None:
            kill_group(current["run"].proc)
        raise SystemExit(130)

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    scored, voided = [], []
    try:
        if not engine.start():
            return 1
        for k in range(1, a.runs + 1):
            if engine.dead():
                log(f"engine died after the last run (see {engine.vlog}); relaunching")
                engine.stop()
                if not engine.start():
                    break
            engine.restarts = 0
            run = current["run"] = Run(harness_argv, a.workdir, a.out)
            log(f"run {k}/{a.runs}: harness pid {run.proc.pid}, log {run.log}")
            outcome, rc = watch(run, engine, a.expected, cap_min)
            if engine.restarts:
                log(f"run {k}: {engine.restarts} in-place engine restart(s)")
            if outcome == "exit" and rc == 0 and run.metrics() is None:
                outcome, rc = "no_metrics", None
            if outcome == "exit" and rc == 0:
                answers = run.answers()
                dead = sum(x.startswith(("Error:", "Connection error")) for x in answers)
                ratio = dead / len(answers) if answers else 0.0
                if ratio > DEAD_ANSWER_MAX:
                    log(f"run {k}: {ratio:.0%} of answers are connection errors; not a score")
                    run.void("vllm_died")
                    voided.append(k)
                    continue
                if dead:
                    log(f"run {k}: {dead} connection-error answers ({ratio:.1%}), kept and scored as wrong")
                scored.append((k, run.metrics()))
                log(f"run {k}: scored, {scored[-1][1]}")
                continue
            why = f"harness_rc{rc}" if outcome == "exit" else outcome
            run.void(why)
            voided.append(k)
            if outcome in ("exit", "engine_lost"):
                log("stopping: the remaining runs would fail the same way")
                break
    finally:
        if current["run"] is not None and current["run"].proc.poll() is None:
            kill_group(current["run"].proc)
        engine.stop()

    log(f"{len(scored)}/{a.runs} runs scored" + (f"; voided: run {voided}" if voided else ""))
    for k, m in scored:
        log(f"  run {k}: {m}")
    return 0 if len(scored) == a.runs else 2


if __name__ == "__main__":
    sys.exit(main())
