"""Qwen3.5 chat-template constants used by the loop and the probe."""
from __future__ import annotations

import json
import os

IM_END = "<|im_end|>"
TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_PLACEHOLDER = "<|vision_start|><|video_pad|><|vision_end|>"

USER_OPEN = "\n<|im_start|>user"
TOOL_RESPONSE_OPEN = "\n<tool_response>\n"
TOOL_RESPONSE_CLOSE = "\n</tool_response>"
ASSISTANT_HEAD = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

TOOL_PARSER = "qwen3_xml"
REASONING_PARSER = "qwen3"

_PLACEHOLDERS = {"image_url": IMAGE_PLACEHOLDER, "video_url": VIDEO_PLACEHOLDER}


def media_turn_text(parts: list) -> str:
    """Text of the user turn that carries `read_*` media."""
    placeholders, texts = [], []
    for part in parts:
        kind = part.get("type")
        if kind == "text":
            texts.append(str(part.get("text", "")))
        elif kind in _PLACEHOLDERS:
            placeholders.append(_PLACEHOLDERS[kind])
        else:
            raise ValueError(f"no placeholder for content part type {kind!r}")
    text = "\n".join(texts)
    return "\n".join(placeholders + [text]) if text else "\n".join(placeholders)

_EXPECTED_SPECIAL = (TOOL_CALL_OPEN, TOOL_CALL_CLOSE, IM_END, IMAGE_PAD, VIDEO_PAD)


def verify(tokenizer) -> None:
    """Check that `tokenizer` matches the constants above."""
    unk = getattr(tokenizer, "unk_token_id", -1)
    for tok in _EXPECTED_SPECIAL:
        tid = tokenizer.convert_tokens_to_ids(tok)
        if not isinstance(tid, int) or tid < 0 or tid == unk:
            raise RuntimeError(f"tokenizer has no special token {tok!r}; this is not a Qwen3.5 tokenizer")
    head = tokenizer.encode(ASSISTANT_HEAD, add_special_tokens=False)
    tail = tokenizer.encode("\n\n", add_special_tokens=False)
    if not head or head[-len(tail):] != tail:
        raise RuntimeError("the assistant header does not end on the '\\n\\n' token; chat template mismatch")
    if len(tokenizer.encode(ANSWER_OPEN, add_special_tokens=False)) != 3:
        raise RuntimeError("'<answer>' does not tokenise as '<' 'answer' '>'")


def _json(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def preflight(student: str, teacher: str) -> str:
    """Launch-time checks on the student and teacher tokenizers and processors."""
    from transformers import AutoTokenizer

    for path in (student, teacher):
        verify(AutoTokenizer.from_pretrained(path, trust_remote_code=True))
    sizes = []
    for path in (student, teacher):
        cfg = _json(os.path.join(path, "config.json")) or {}
        sizes.append((cfg.get("text_config") or cfg).get("vocab_size"))
    if sizes[0] != sizes[1]:
        raise RuntimeError(f"vocab_size differs: student {sizes[0]} vs teacher {sizes[1]}")
    pre = [_json(os.path.join(p, "preprocessor_config.json")) for p in (student, teacher)]
    if pre[0] is not None and pre[1] is not None and pre[0] != pre[1]:
        raise RuntimeError("preprocessor_config.json differs between student and teacher")
    return f"student={os.path.basename(student)} teacher={os.path.basename(teacher)} vocab={sizes[0]}"
