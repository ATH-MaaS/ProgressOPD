"""Code executor: run a Python program in a sandboxed child process."""
import asyncio
import io
import json
import logging
import os
import re
import select
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import redirect_stdout
from typing import Any, Dict

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

logger = logging.getLogger(__name__)

try:
    from .integrity_guard import BLOCK_MESSAGE, gold_fetch_attempt
except ImportError:
    from integrity_guard import BLOCK_MESSAGE, gold_fetch_attempt

UNSAFE_PATTERNS = [
    r'(?<!\w)(subprocess|multiprocessing|threading|ctypes|_thread)\s*[.\(]',
    r'os\.(system|popen|fork|kill|remove|rmdir|unlink)\s*\(',
    r'shutil\.(rmtree|move)\s*\(',
    r'(?<!\w)(eval|exec|__import__|compile)\s*\(',
    r'socket\.socket\s*\(',
]

ALLOWED_IMPORTS = """
import numpy as np
import pandas as pd
import sympy
import math
import json
import csv
import datetime
import random
import string
import re
import collections
import itertools
import openpyxl
import pyarrow
import fastparquet
import h5py
from PIL import Image
import fpdf
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
import yaml
import sqlite3
import pickle
import logging
import tarfile
import gzip
import zipfile
import wave
import xml.etree.ElementTree as ET
from sympy import symbols, Eq, solve, simplify, expand, factor
from collections import Counter, defaultdict
from itertools import combinations, permutations
from functools import reduce
"""

EXEC_TIMEOUT_S = 30.0
TIMEOUT_MESSAGE = "Code execution timed out after 30 seconds"
SETUP_TIMEOUT_S = 120.0
MEMORY_LIMIT_GB = 32


class CodeExecutionError(Exception):
    pass


class SafeRuntime:
    def __init__(self):
        self._global_vars = {}
        exec(ALLOWED_IMPORTS, self._global_vars)

    def exec_code(self, code: str) -> None:
        for pattern in UNSAFE_PATTERNS:
            if re.search(pattern, code):
                raise CodeExecutionError("Unsafe code pattern detected. Execution blocked for security reasons.")
        exec(code, self._global_vars)

    def eval_code(self, expr: str) -> Any:
        return eval(expr, self._global_vars)


def _fresh(error: Any = None) -> Dict[str, Any]:
    return {"stdout": "", "result": None, "error": error}


def _last_expression(runtime: SafeRuntime, code: str, result: Dict[str, Any]) -> None:
    """If the last line is an expression, its value becomes `result`."""
    try:
        code_lines = code.strip().split('\n')
        if code_lines:
            last_line = code_lines[-1].strip()
            if (last_line and
                    not last_line.startswith(('import', 'from', 'def', 'class', 'if', 'for', 'while', 'try', 'with', '#')) and
                    '=' not in last_line.split('(')[0] and
                    not last_line.endswith(':')):
                try:
                    expr_result = runtime.eval_code(last_line)
                    if expr_result is not None:
                        result["result"] = str(expr_result)
                except:
                    pass
    except:
        pass


_CHILD_ENTRY = (
    "import sys; sys.path.insert(0, %r); import code_executor as _m; _m._sandbox_child_main()" % CURRENT_DIR
)


def _apply_memory_limit() -> None:
    try:
        import resource
        limit = int(MEMORY_LIMIT_GB * (1 << 30))
        _soft, hard = resource.getrlimit(resource.RLIMIT_DATA)
        if hard != resource.RLIM_INFINITY and hard < limit:
            limit = hard
        resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    except Exception:
        pass


def _sandbox_child_main() -> None:
    proto = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    result = _fresh()

    def emit_and_exit() -> None:
        try:
            proto.write((json.dumps(result) + "\n").encode("utf-8"))
        finally:
            os._exit(0)

    try:
        runtime = SafeRuntime()
    except Exception as e:
        result["error"] = f"Execution error: {str(e)}"
        emit_and_exit()
    _apply_memory_limit()
    proto.write(b"READY\n")

    code = sys.stdin.buffer.read().decode("utf-8")
    stdout_capture = io.StringIO()
    try:
        with redirect_stdout(stdout_capture):
            runtime.exec_code(code)
    except CodeExecutionError as e:
        result["error"] = str(e)
        emit_and_exit()
    except SystemExit as e:
        if e.code in (None, 0):
            stdout_capture.seek(0)
            result["stdout"] = stdout_capture.read().strip()
        else:
            result["error"] = f"Execution error: SystemExit: {e.code}"
        emit_and_exit()
    except BaseException as e:
        result["error"] = f"Execution error: {str(e)}"
        emit_and_exit()

    stdout_capture.seek(0)
    result["stdout"] = stdout_capture.read().strip()
    _last_expression(runtime, code, result)
    emit_and_exit()


class _PipeReader:
    """Line reader over a pipe with a deadline."""

    def __init__(self, fd: int):
        self.fd = fd
        self.buf = bytearray()
        self.eof = False
        self.poller = select.poll()
        self.poller.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)

    def readline(self, deadline: float):
        """('line', bytes) | ('eof', None) | ('timeout', None)."""
        while True:
            nl = self.buf.find(b"\n")
            if nl >= 0:
                line = bytes(self.buf[:nl])
                del self.buf[:nl + 1]
                return "line", line
            if self.eof:
                return "eof", None
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.poller.poll(max(1, int(remaining * 1000))):
                return "timeout", None
            chunk = os.read(self.fd, 1 << 16)
            if not chunk:
                self.eof = True
                continue
            self.buf += chunk


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        proc.wait(timeout=10)
    except Exception:
        pass


def _parse_result(line: bytes) -> Dict[str, Any]:
    try:
        obj = json.loads(line.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("not a dict")
    except Exception as e:
        return _fresh(f"Execution error: unreadable sandbox result ({e})")
    out = _fresh()
    for k in ("stdout", "result", "error"):
        v = obj.get(k, out[k])
        out[k] = v if (v is None or isinstance(v, str)) else str(v)
    if out["stdout"] is None:
        out["stdout"] = ""
    return out


def _run_in_subprocess(code: str, timeout: float) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="omni-exec-") as workdir:
        return _run_child(code, timeout, workdir)


def _run_child(code: str, timeout: float, workdir: str) -> Dict[str, Any]:
    # Do not pass the judge, search or ASR credentials to model-generated code.
    env = {"HOME": workdir, "TMPDIR": workdir, "PATH": os.defpath}
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        value = os.environ.get(key, "")
        if re.fullmatch(r"[0-9]+", value):
            env[key] = value
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _CHILD_ENTRY], cwd=workdir,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=None, env=env,
        start_new_session=True, close_fds=True,
    )
    reader = _PipeReader(proc.stdout.fileno())
    try:
        kind, first = reader.readline(time.monotonic() + SETUP_TIMEOUT_S)
        if kind != "line":
            return _fresh(f"Execution error: sandbox failed to start ({kind}, exit {proc.poll()})")
        if first.strip() != b"READY":
            return _parse_result(first)
        try:
            proc.stdin.write(code.encode("utf-8"))
            proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass
        try:
            proc.stdin.close()
        except OSError:
            pass
        kind, line = reader.readline(time.monotonic() + timeout)
        if kind == "timeout":
            return _fresh(TIMEOUT_MESSAGE)
        if kind == "eof":
            rc = proc.poll()
            if rc is None:
                try:
                    rc = proc.wait(timeout=5)
                except Exception:
                    rc = None
            return _fresh(f"Execution error: sandbox exited unexpectedly (code {rc})")
        return _parse_result(line)
    finally:
        _kill_group(proc)
        for f in (proc.stdin, proc.stdout):
            try:
                if f is not None:
                    f.close()
            except OSError:
                pass


async def code_executor(code: str) -> Dict[str, Any]:
    """Run `code`; returns {"stdout", "result", "error"}."""
    result = _fresh()
    hit = gold_fetch_attempt(code)
    if hit:
        result["error"] = f"{BLOCK_MESSAGE} (matched '{hit}')"
        return result
    try:
        return await asyncio.to_thread(_run_in_subprocess, code.strip(), EXEC_TIMEOUT_S)
    except Exception as e:
        result["error"] = f"Execution error: {str(e)}"
        return result


def get_openai_function_code_executor() -> dict:
    description = (
        "Execute Python code in a secure sandbox environment. Use this tool for:\n"
        "1. Complex mathematical computations (algebra, calculus, statistics, etc.)\n"
        "2. Data processing and analysis\n"
        "Available modules: numpy, pandas, sympy, math, json, csv, datetime, random, collections, itertools, requests\n"
        "Use print() to output results."
    )
    return {
        "type": "function",
        "function": {
            "name": "code_executor",
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute."
                    }
                },
                "required": ["code"]
            }
        }
    }
