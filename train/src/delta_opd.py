"""Δ-OPD: which assistant turns of an episode are supervised, by which divergence, with what weight."""
from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, replace

TURNS_KEY = "opd_turns_json"
GOLD_KEY = "opd_delta_gold"
LLM_EQ_KEY = "opd_delta_llm_eq"
V_KEY = "opd_turn_v"
V_OK_KEY = "opd_turn_v_ok"
N_TURNS_KEY = "opd_turn_n"

ROUTE_REV = 1
ROUTE_FWD = 2
BUCKET_NONE = -1

KIND_CALL = "call"
KIND_ANSWER = "answer"
KIND_NO_CALL = "no_call"
KIND_CAPPED = "capped"
KIND_TRUNC = "trunc"
KINDS = (KIND_CALL, KIND_ANSWER, KIND_NO_CALL, KIND_CAPPED, KIND_TRUNC)
TERMINAL_KINDS = (KIND_ANSWER, KIND_NO_CALL)
INTERACTION_KINDS = (KIND_CALL, KIND_CAPPED, KIND_TRUNC)

LLM_EQ_UNKNOWN = -1
SCHEMA_VERSION = 1

TAU = 0.05


def max_turns() -> int:
    raw = os.environ.get("DOPD_MAX_TURNS", "").strip()
    return int(raw) if raw else 16


@dataclass
class Turn:
    """One assistant turn in response-offset coordinates."""

    s: int
    e: int
    after: int | None = None
    dup: int = 0
    kind: str = KIND_CALL

    def n_tokens(self) -> int:
        return max(0, self.e - self.s)


def spans_from_mask(mask: list[int]) -> list[tuple[int, int, int | None]]:
    """(s, e, after) for every run of 1s in the response mask."""
    spans: list[tuple[int, int, int | None]] = []
    n, i = len(mask), 0
    while i < n:
        if int(mask[i]) != 1:
            i += 1
            continue
        s = i
        while i < n and int(mask[i]) == 1:
            i += 1
        e = i
        while i < n and int(mask[i]) != 1:
            i += 1
        spans.append((s, e, i if i > e else None))
    return spans


def turns_to_json(turns: list[Turn], n_resp: int, n_gen: int) -> str:
    return json.dumps({"v": SCHEMA_VERSION, "n_resp": int(n_resp), "n_gen": int(n_gen),
                       "turns": [asdict(t) for t in turns]}, ensure_ascii=False)


def turns_from_json(raw) -> tuple[list[Turn], int, int] | None:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return None
        obj = json.loads(raw)
    elif isinstance(raw, dict):
        obj = raw
    else:
        return None
    if int(obj.get("v", -1)) != SCHEMA_VERSION:
        raise ValueError(f"{TURNS_KEY}: schema v{obj.get('v')} != {SCHEMA_VERSION}")
    turns = [Turn(**{k: t[k] for k in ("s", "e", "after", "dup", "kind") if k in t}) for t in obj["turns"]]
    return turns, int(obj["n_resp"]), int(obj["n_gen"])


def check_turn_table(turns: list[Turn], n_resp: int, n_gen: int) -> None:
    """The turns must tile the student's tokens exactly, in order, inside the row."""
    prev_end = covered = 0
    for i, t in enumerate(turns):
        if t.kind not in KINDS:
            raise ValueError(f"turn {i}: unknown kind {t.kind!r}")
        if not (0 <= t.s <= t.e <= n_resp):
            raise ValueError(f"turn {i}: span [{t.s}, {t.e}) outside response of {n_resp}")
        if t.s < prev_end:
            raise ValueError(f"turn {i}: starts at {t.s} before previous turn ended at {prev_end}")
        if t.after is not None:
            if not (t.e <= t.after <= n_resp):
                raise ValueError(f"turn {i}: after={t.after} not in [{t.e}, {n_resp}]")
            if i + 1 < len(turns) and turns[i + 1].s != t.after:
                raise ValueError(f"turn {i}: after={t.after} but turn {i + 1} starts at {turns[i + 1].s}")
        elif i + 1 < len(turns):
            raise ValueError(f"turn {i}: no after state but a turn {i + 1} follows")
        covered += t.n_tokens()
        prev_end = t.after if t.after is not None else t.e
    if covered != n_gen:
        raise ValueError(f"turns cover {covered} student tokens, row says {n_gen}")


def call_signature(name: str, params: dict | None) -> tuple:
    """Signature of a tool call: name and normalised parameters."""
    def norm(v):
        if isinstance(v, str):
            return v.strip()
        try:
            return json.dumps(v, ensure_ascii=False, sort_keys=True)
        except TypeError:
            return str(v).strip()
    return (name, tuple(sorted((str(k), norm(v)) for k, v in (params or {}).items())))


def v_list_from_row(v_row, ok_row, n_turns: int) -> list[float | None]:
    """The probe's padded tensors -> the `v` list (len n_turns + 1) the planner wants."""
    out: list[float | None] = []
    for t in range(n_turns + 1):
        ok = t < len(ok_row) and float(ok_row[t]) > 0.5
        val = float(v_row[t]) if ok else None
        if val is not None and (math.isnan(val) or math.isinf(val)):
            val = None
        out.append(val)
    return out


@dataclass
class TurnPlan:
    z: int
    route: int
    w: float
    delta: float | None
    scored: bool


def plan_turns(turns: list[Turn], v: list[float | None]) -> list[TurnPlan]:
    """The stall rule and the route for every turn of one episode."""
    if len(v) != len(turns) + 1:
        raise ValueError(f"need {len(turns) + 1} V values, got {len(v)}")
    plans: list[TurnPlan] = []
    for t, turn in enumerate(turns):
        v_before, v_after = v[t], v[t + 1]
        scored = v_before is not None and v_after is not None and turn.after is not None
        delta = float(v_after) - float(v_before) if scored else None
        if turn.kind in TERMINAL_KINDS:
            plans.append(TurnPlan(0, ROUTE_REV, 1.0, None, False))
            continue
        if turn.kind not in INTERACTION_KINDS:
            raise ValueError(f"turn {t}: unknown kind {turn.kind!r}")
        if turn.kind == KIND_CAPPED:
            z = 1
        else:
            z = int((scored and abs(delta) <= TAU) or bool(turn.dup))
        plans.append(TurnPlan(z, ROUTE_FWD if z else ROUTE_REV, 1.0, delta, scored))
    return plans


def is_ready(vt, v_ans) -> bool:
    """Strictly more likely to answer right from here than from where the student finally answered."""
    return vt is not None and v_ans is not None and float(vt) > float(v_ans)


def readiness_boundary(turns: list[Turn], v: list, plans: list[TurnPlan]) -> int | None:
    """t*: earliest call turn before the answer turn that is a stall and ready, or None."""
    t_ans = len(turns) - 1
    if t_ans < 1 or v[t_ans] is None:
        return None
    for t in range(t_ans):
        if turns[t].kind == KIND_CALL and plans[t].z and is_ready(v[t], v[t_ans]):
            return t
    return None


def select_supervision(turns: list[Turn], base_plans: list[TurnPlan], v: list,
                       outcome: int | None) -> list[TurnPlan]:
    """Readiness boundary."""
    if len(base_plans) != len(turns):
        raise ValueError(f"select_supervision: {len(base_plans)} plans for {len(turns)} turns")
    if len(v) != len(turns) + 1:
        raise ValueError(f"select_supervision: need {len(turns) + 1} V values, got {len(v)}")
    for i, t in enumerate(turns):
        if t.kind not in KINDS:
            raise ValueError(f"select_supervision: turn {i} has unknown kind {t.kind!r}")
    t_ans = len(turns) - 1
    certified = t_ans >= 0 and turns[t_ans].kind == KIND_ANSWER and outcome is not None and int(outcome) == 1
    t_star = readiness_boundary(turns, v, base_plans) if certified else None
    out = []
    for t, p in enumerate(base_plans):
        ready_stall = t_star is not None and t >= t_star and p.z and is_ready(v[t], v[t_ans])
        out.append(replace(p, w=0.0 if ready_stall or t >= t_ans + certified else p.w))
    return out


def plan_episode(turns: list[Turn], v: list, outcome: int | None) -> list[TurnPlan]:
    """Base plan + selection: the complete Δ-OPD plan of one episode."""
    return select_supervision(turns, plan_turns(turns, v), v, outcome)


def expand_positions(turns: list[Turn], plans: list[TurnPlan], n_resp: int):
    """Per-response-offset (route, weight, turn_len, is_student_token)."""
    route = [ROUTE_REV] * n_resp
    weight = [0.0] * n_resp
    tlen = [0] * n_resp
    tabled = [False] * n_resp
    for turn, plan in zip(turns, plans):
        n = turn.n_tokens()
        for j in range(turn.s, min(turn.e, n_resp)):
            route[j], weight[j], tlen[j], tabled[j] = plan.route, plan.w, n, True
    return route, weight, tlen, tabled


def position_weights(weight: list[float], tlen: list[int], mean_len: float) -> list[float]:
    """Per-token weights u_i = w_t · n̄ / n_t on student tokens."""
    return [0.0 if (n <= 0 or w <= 0.0) else float(w) * float(mean_len) / float(n)
            for w, n in zip(weight, tlen)]


def supervised_turn_lengths(turns: list[Turn], plans: list[TurnPlan]) -> list[int]:
    return [t.n_tokens() for t, p in zip(turns, plans) if p.w > 0.0 and t.n_tokens() > 0]


def mean_unit_len(lens: list[int]) -> float:
    return float(sum(lens)) / float(len(lens)) if lens else 1.0


def row_weights(turns: list[Turn], plans: list[TurnPlan], n_resp: int, mean_len: float):
    """(route, u, tabled) per response offset of one row."""
    route, weight, tlen, tabled = expand_positions(turns, plans, n_resp)
    return route, position_weights(weight, tlen, mean_len), tabled
