"""Per-episode annotations for the online loop: turn table and answer verdict."""
from __future__ import annotations

import asyncio
import collections
import json
import os
import re
from pathlib import Path

import delta_opd as D

_HERE = Path(__file__).resolve().parent
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

JUDGE_PROMPT = """Please determine if the model correctly predicted the answer.
Question: {question}
Model Predicted Answer: {predicted}
Labeled Answer: {standard}
Return 'Correct' if the model's prediction is completely accurate, otherwise return 'Incorrect'. Provide only this single word response."""

JUDGE_CONC = 8
JUDGE_RETRIES = 3
JUDGE_TIMEOUT = 60.0

_ITEM_INDEX: dict | None = None
_ENDPOINT: dict | None = None
_SEM: asyncio.Semaphore | None = None
_CLIENT = None
_CACHE: dict[tuple, int] = {}


def normalize_text(s) -> str:
    if not s:
        return ""
    s = str(s).lower().replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return " ".join(s.split())


def predicted_answer(text: str) -> str:
    """The last `<answer>…</answer>`, else the last 20 words."""
    matches = _ANSWER.findall(text or "")
    if matches:
        return matches[-1].strip()
    return " ".join((text or "").split()[-20:])


def item_index() -> dict:
    """`item_id` -> metadata row (question / answer / reference_answers), loaded once."""
    global _ITEM_INDEX
    if _ITEM_INDEX is None:
        path = os.environ.get("DOPD_ITEM_META") or ""
        index: dict = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                rows = json.load(fh)
            rows = rows if isinstance(rows, list) else list(rows.values())
            for row in rows:
                if isinstance(row, dict) and row.get("id", row.get("item_id")) is not None:
                    index[str(row.get("id", row.get("item_id")))] = row
        _ITEM_INDEX = index
    return _ITEM_INDEX


def endpoint() -> dict:
    global _ENDPOINT
    if _ENDPOINT is None:
        base = os.environ.get("JUDGE_BASE_URL") or ""
        key = os.environ.get("JUDGE_API_KEY") or ""
        model = os.environ.get("JUDGE_MODEL") or ""
        if not (base and key and model):
            with open(_HERE.parents[1] / "eval" / "config" / "config.json", encoding="utf-8") as fh:
                block = json.load(fh)["evaluation"]
            base, key, model = base or block["base_url"], key or block["api_key"], model or block["model"]
        _ENDPOINT = {"base_url": base.rstrip("/"), "api_key": key, "model": model}
    return _ENDPOINT


def _refs(gold: str, row: dict) -> list[str]:
    refs = [str(a) for a in (row.get("reference_answers") or []) if str(a).strip()]
    if not refs and gold and gold.strip():
        refs = [gold]
    return refs


def _question(row: dict, kwargs: dict) -> str:
    q = str(row.get("question") or "").strip()
    if q:
        return q
    for m in reversed(list(kwargs.get("raw_prompt") or [])):
        if isinstance(m, dict) and m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c.strip()
            if isinstance(c, list):
                return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text").strip()
    return ""


async def _judge(question: str, predicted: str, standard: str) -> int:
    global _SEM, _CLIENT
    if _SEM is None:
        _SEM = asyncio.Semaphore(JUDGE_CONC)
    if _CLIENT is None:
        import httpx

        _CLIENT = httpx.AsyncClient(timeout=JUDGE_TIMEOUT + 30, trust_env=False)
    ep = endpoint()
    payload = {
        "model": ep["model"],
        "messages": [{"role": "user", "content": JUDGE_PROMPT.format(question=question, predicted=predicted, standard=standard)}],
        "max_tokens": 40960,
        "temperature": 0,
        "chat_template_kwargs": {"thinking": False},
    }
    headers = {"Authorization": f"Bearer {ep['api_key']}", "Content-Type": "application/json"}
    async with _SEM:
        for attempt in range(JUDGE_RETRIES):
            try:
                resp = await _CLIENT.post(f"{ep['base_url']}/chat/completions", json=payload, headers=headers, timeout=JUDGE_TIMEOUT)
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"].get("content") or ""
                if "</think>" in content:
                    content = content.split("</think>")[-1].strip()
                if not content.strip():
                    raise ValueError("empty judge content")
                return 0 if "Incorrect" in content else 1
            except Exception:
                if attempt < JUDGE_RETRIES - 1:
                    await asyncio.sleep(2.0 * (2 ** attempt))
    return D.LLM_EQ_UNKNOWN


async def certify(answer_turn_text: str, gold: str, item_id, kwargs: dict) -> int:
    """Harness verdict on a native answer: EM, else the judge, else UNKNOWN."""
    row = item_index().get(str(item_id or "")) or {}
    refs = _refs(gold, row)
    pred = predicted_answer(answer_turn_text)
    if not refs or not pred.strip():
        return 0
    if any(normalize_text(pred) == normalize_text(r) for r in refs):
        return 1
    question = _question(row, kwargs)
    if not question:
        return D.LLM_EQ_UNKNOWN
    standard = str(refs[0]) if len(refs) == 1 else "Any one of these labeled answers is acceptable:\n- " + "\n- ".join(refs)
    key = (str(item_id), normalize_text(pred), normalize_text(standard))
    if key not in _CACHE:
        verdict = await _judge(question, pred, standard)
        if verdict == D.LLM_EQ_UNKNOWN:
            return verdict
        _CACHE[key] = verdict
    return _CACHE[key]


def last_turn_kind(stats: dict, has_after: bool) -> str:
    g = lambda k: int(stats.get(k, 0) or 0)
    if g("capped_turn"):
        return D.KIND_CAPPED
    if g("answered"):
        return D.KIND_ANSWER
    if g("ended_no_call"):
        return D.KIND_NO_CALL
    return D.KIND_CALL if has_after else D.KIND_TRUNC


def build_turn_table(response_ids: list, response_mask: list, stats: dict, decode, parse_calls,
                     closed_only, turn_cap: int) -> list[D.Turn]:
    spans = D.spans_from_mask(response_mask)
    turns: list[D.Turn] = []
    seen: collections.Counter = collections.Counter()
    for k, (s, e, after) in enumerate(spans):
        text = decode(response_ids[s:e])
        calls = parse_calls(text)
        if e - s >= turn_cap:
            calls = closed_only(calls, text)
        sigs = [D.call_signature(n, p) for n, p in calls]
        dup = int(any(seen[sig] > 0 for sig in sigs))
        seen.update(sigs)
        kind = last_turn_kind(stats, after is not None) if k == len(spans) - 1 else D.KIND_CALL
        turns.append(D.Turn(s=s, e=e, after=after, dup=dup, kind=kind))
    return turns


async def annotate(tokenizer, response_ids: list, response_mask: list, stats: dict, gold: str,
                   item_id, kwargs: dict, parse_calls, closed_only, turn_cap: int) -> dict:
    """extra_fields for one finished episode; raises if the table does not tile the row."""
    decode = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    turns = build_turn_table(response_ids, response_mask, stats, decode, parse_calls, closed_only, turn_cap)
    n_resp = len(response_ids)
    n_gen = int(sum(1 for m in response_mask if int(m) == 1))
    D.check_turn_table(turns, n_resp, n_gen)
    out = {D.TURNS_KEY: D.turns_to_json(turns, n_resp, n_gen), D.GOLD_KEY: gold, D.LLM_EQ_KEY: D.LLM_EQ_UNKNOWN}
    if turns and turns[-1].kind == D.KIND_ANSWER and gold.strip():
        last = turns[-1]
        out[D.LLM_EQ_KEY] = int(await certify(decode(response_ids[last.s:last.e]), gold, item_id, kwargs))
    return out
