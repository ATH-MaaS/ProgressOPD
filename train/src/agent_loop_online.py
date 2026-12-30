"""Online multi-turn rollout: the student runs each item from its first turn to its answer."""
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import re
import time
import uuid
from typing import Any

from PIL import Image

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.dataset.vision_utils import process_image
from verl.utils.tokenizer import build_multimodal_processor_inputs, normalize_token_ids

import delta_opd as D
import episode_certify
import qwen35 as Q

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

TOOLS_COLUMN = "tools_json"
MAX_TURNS = int(os.environ.get("DOPD_MAX_TURNS", "16"))
TURN_CAP = int(os.environ.get("DOPD_TURN_CAP", "2048"))
MIN_TURN_TOKENS = 256
EPISODE_TIMEOUT_S = 900.0
SEARCH_TOP_K = 10
SEARCH_TIMEOUT_S = 60.0
PAGE_TIMEOUT_S = 90.0
CODE_TIMEOUT_S = 60.0
IMAGE_LIMIT = 80
VIDEO_LIMIT = 1
READ_TOOLS = ("read_image", "read_video", "read_audio")
LOG_FIRST_N = 8

_DATA_URL_RE = re.compile(r"^data:([^;,]+);base64,(.*)$", re.S)
_TIMEOUT = object()


_HARNESS = None


def harness():
    """The evaluation harness's agent, used for `read_*` tool handling."""
    global _HARNESS
    if _HARNESS is None:
        import run_base_agent as rba

        _HARNESS = rba.QwenBaseAgent(api_key="unused", model="unused", api_base_url="http://127.0.0.1:1/v1",
                                     enable_active_perception=True)
    return _HARNESS


def item_media(item_id) -> list:
    """The item's `omni_modal_input` resolved against DOPD_MEDIA_ROOT."""
    import run_base_agent as rba

    item = episode_certify.item_index().get(str(item_id))
    if item is None:
        raise KeyError(f"item {item_id!r} is not in DOPD_ITEM_META")
    root = os.environ.get("DOPD_MEDIA_ROOT") or ""
    return [{**m, "path": rba.resolve_path(m["path"], root)} for m in item.get("omni_modal_input") or []
            if "path" in m and str(m.get("type") or "").lower() != "audio"]


async def _search(query: str):
    from tools.web_tools import web_search

    try:
        return await asyncio.wait_for(web_search(query, SEARCH_TOP_K), timeout=SEARCH_TIMEOUT_S)
    except Exception as error:
        logger.warning("web_search failed for %r: %s", query[:60], error)
        return None


async def _browse(urls: list):
    from tools.web_tools import page_browser

    try:
        return await asyncio.wait_for(page_browser(list(urls)), timeout=PAGE_TIMEOUT_S)
    except Exception as error:
        logger.warning("page_browser failed for %r: %s", urls[:2], error)
        return None


async def _read(name: str, params: dict, id_map: dict):
    return await asyncio.get_running_loop().run_in_executor(None, harness().active_perception, name, params, id_map)


async def _code(code: str):
    from tools.code_executor import code_executor

    try:
        return await asyncio.wait_for(code_executor(code), timeout=CODE_TIMEOUT_S)
    except Exception as error:
        return {"stdout": "", "result": None, "error": f"{type(error).__name__}: {error}"}


def _as_text(value) -> str:
    return value if isinstance(value, str) else ("" if value is None else str(value))


def urls_param(raw) -> list:
    """`urls` as a list (the parser decodes the array schema), a JSON array text, or one URL."""
    if isinstance(raw, (list, tuple)):
        return [str(u).strip() for u in raw if str(u).strip()]
    text = _as_text(raw).strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return []
        return [str(u).strip() for u in parsed if str(u).strip()] if isinstance(parsed, list) else []
    return [text]


class ToolCallParser:
    """vLLM's tool parser driven as the evaluation server drives it."""

    _cache: dict = {}

    def __init__(self, tokenizer, tools: list):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
        from vllm.tool_parsers import ToolParserManager

        self.request = ChatCompletionRequest(model="student", messages=[{"role": "user", "content": "."}], tools=tools)
        self.parser = ToolParserManager.get_tool_parser(Q.TOOL_PARSER)(tokenizer, tools=self.request.tools)

    @classmethod
    def for_tools(cls, tokenizer, tools: list) -> "ToolCallParser":
        key = json.dumps(tools, sort_keys=True)
        if key not in cls._cache:
            cls._cache[key] = cls(tokenizer, tools)
        return cls._cache[key]

    def __call__(self, text: str) -> list:
        calls = []
        for tc in self.parser.extract_tool_calls(text or "", self.request).tool_calls or []:
            fn = tc.function
            if fn is None or not fn.name:
                continue
            try:
                args = json.loads(fn.arguments) if isinstance(fn.arguments, str) else (fn.arguments or {})
            except Exception:
                args = {}
            calls.append((fn.name, args if isinstance(args, dict) else {}))
        return calls


def closed_calls(calls: list, text: str) -> list:
    """On a capped turn only the calls closed with `</tool_call>` were decided."""
    return calls[: text.count(Q.TOOL_CALL_CLOSE)]


def observation_tail(turn_text: str, tool_texts: list, media_text: str | None = None) -> str:
    body = "".join(Q.TOOL_RESPONSE_OPEN + t + Q.TOOL_RESPONSE_CLOSE for t in tool_texts)
    out = ("" if turn_text.endswith(Q.IM_END) else Q.IM_END) + Q.USER_OPEN + body
    if media_text is not None:
        out += Q.IM_END + "\n<|im_start|>user\n" + media_text
    return out + Q.ASSISTANT_HEAD


def pad_runs(ids: list, pad_id: int) -> int:
    """Contiguous runs of `pad_id`: one per image, one per temporal patch of a video."""
    runs, prev = 0, False
    for t in ids:
        cur = t == pad_id
        runs += int(cur and not prev)
        prev = cur
    return runs


def _media_counts(parts: list) -> tuple[int, int]:
    return (sum(1 for p in parts if p.get("type") == "image_url"),
            sum(1 for p in parts if p.get("type") == "video_url"))


def _data_url_bytes(url: str) -> bytes:
    m = _DATA_URL_RE.match(url or "")
    if not m:
        raise ValueError("media part is not a base64 data URL")
    return base64.b64decode(m.group(2))


def _recoverable(error: Exception) -> bool:
    """Media the processor refuses becomes a tool error for that call."""
    return isinstance(error, ValueError) and str(error).startswith(
        ("absolute aspect ratio must be smaller than ", "video decode failed"))


async def _bounded(coro, deadline: float):
    left = deadline - time.time()
    if left <= 0:
        coro.close()
        return _TIMEOUT
    try:
        return await asyncio.wait_for(coro, timeout=left)
    except asyncio.TimeoutError:
        return _TIMEOUT


async def run_tool(name: str, params: dict, get_id_map, deadline: float) -> tuple[Any, list]:
    """One tool call: (result object, media parts)."""
    if name == "web_search":
        q = _as_text(params.get("query")).strip()
        res = await _bounded(_search(q), deadline) if q else None
        if res is _TIMEOUT:
            return {"error": "web_search: timed out (episode wall clock)"}, []
        return (res if res is not None else {"error": "web_search failed" if q else "empty query"}), []
    if name == "page_browser":
        urls = urls_param(params.get("urls"))
        pages = await _bounded(_browse(urls), deadline) if urls else None
        if pages is _TIMEOUT:
            return {"error": "page_browser: timed out (episode wall clock)"}, []
        return (pages if pages else {"error": "page_browser failed" if urls else "no urls"}), []
    if name == "code_executor":
        return await _code(_as_text(params.get("code"))), []
    if name in READ_TOOLS:
        res = await _bounded(_read(name, dict(params), get_id_map()), deadline)
        if res is _TIMEOUT:
            return {"status": "error", "message": f"{name}: timed out (episode wall clock)"}, []
        return res
    return {"error": f"Tool {name} not found."}, []


def _gold(kwargs) -> str:
    rm = kwargs.get("reward_model")
    if isinstance(rm, str):
        rm = json.loads(rm)
    return str((rm or {}).get("ground_truth") or "") if isinstance(rm, dict) else ""


class OnlineToolAgentLoop(SingleTurnAgentLoop):
    """Online multi-turn agent loop."""

    _pad_ids: tuple | None = None
    _logged = 0

    def _media_pad_ids(self) -> tuple:
        cls = type(self)
        if cls._pad_ids is None:
            Q.verify(self.tokenizer)
            cls._pad_ids = tuple(self.tokenizer.convert_tokens_to_ids(t) for t in (Q.IMAGE_PAD, Q.VIDEO_PAD))
        return cls._pad_ids

    async def _decode_media(self, parts: list) -> tuple[list, list]:
        """The harness's media parts as (images, videos) for the rollout engine and the model."""
        import video_proxy32

        loop = asyncio.get_running_loop()
        patch = getattr(getattr(self.processor, "image_processor", None), "patch_size", 14)
        images, videos = [], []
        for part in parts:
            kind = part.get("type")
            if kind == "text":
                continue
            if kind == "image_url":
                pil = Image.open(io.BytesIO(_data_url_bytes(part["image_url"]["url"])))
                pil.load()
                images.append(await loop.run_in_executor(
                    None, lambda p=pil: process_image({"image": p}, image_patch_size=patch)))
            elif kind == "video_url":
                blob = _data_url_bytes(part["video_url"]["url"])
                videos.append(await loop.run_in_executor(None, video_proxy32.sample_like_vllm, blob))
            else:
                raise RuntimeError(f"cannot attach a {kind!r} part for this student")
        return images, videos

    def _encode_with_media(self, text: str, images: list, videos: list, mm_kwargs: dict) -> list:
        inputs = build_multimodal_processor_inputs(
            self.processor, text=[text], images=images or None, videos=videos or None,
            audio=None, mm_processor_kwargs=mm_kwargs)
        return list(normalize_token_ids(inputs.pop("input_ids")))

    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        import run_base_agent as rba

        priority = int(priority)
        tools = kwargs.get(TOOLS_COLUMN)
        if isinstance(tools, str):
            tools = json.loads(tools)
        if not tools:
            raise ValueError(f"column {TOOLS_COLUMN!r} is missing or empty; the student must see the "
                             "tool schemas mounted for this item")
        messages = [dict(m) for m in kwargs["raw_prompt"]]
        if not messages or messages[-1].get("role") != "user":
            raise ValueError(f"the prompt must end on the first user turn, got roles {[m.get('role') for m in messages]}")
        extra_info = kwargs.get("extra_info") or {}
        if isinstance(extra_info, str):
            extra_info = json.loads(extra_info)
        item_id = extra_info.get("item_id")
        gold = _gold(kwargs)

        mm = dict(await self.process_multi_modal_info(messages))
        images, videos, audios = mm.get("images"), mm.get("videos"), mm.get("audios")
        mm_kwargs = self._get_mm_processor_kwargs(audios)
        prompt_ids = list(await self.apply_chat_template(
            messages, tools=tools, images=images, videos=videos, audios=audios, mm_processor_kwargs=mm_kwargs))
        parse_calls = ToolCallParser.for_tools(self.tokenizer, tools)
        image_pad, video_pad = self._media_pad_ids()
        video_runs = pad_runs(prompt_ids, video_pad)

        budget = int(self.response_length)
        deadline = time.time() + EPISODE_TIMEOUT_S
        response_ids: list[int] = []
        response_mask: list[int] = []
        logprobs: list[float] = []
        want_lp = None
        id_map: dict | None = None
        read_videos = 0
        stats = {"turns": 0, "calls": 0, "answered": 0, "ended_no_call": 0, "capped_turn": 0,
                 "truncated": 0, "timeout": 0}
        t_gen = t_tool = 0.0

        def get_id_map() -> dict:
            nonlocal id_map
            if id_map is None:
                id_map = harness()._build_media_id_map(item_media(item_id))
            return id_map

        for _ in range(MAX_TURNS):
            room = budget - len(response_ids)
            if room < MIN_TURN_TOKENS:
                stats["truncated"] = 1
                break
            left = deadline - time.time()
            if left <= 0:
                stats["timeout"] = 1
                break
            sp = dict(sampling_params)
            sp["max_tokens"] = min(TURN_CAP, room)
            t0 = time.time()
            try:
                out = await asyncio.wait_for(self.server_manager.generate(
                    request_id=uuid.uuid4().hex, prompt_ids=prompt_ids + response_ids, sampling_params=sp,
                    image_data=images, audio_data=audios, video_data=videos,
                    mm_processor_kwargs=mm_kwargs, priority=priority), timeout=max(left, 60.0))
            except asyncio.TimeoutError:
                t_gen += time.time() - t0
                stats["timeout"] = 1
                break
            t_gen += time.time() - t0
            gen = list(out.token_ids)
            if want_lp is None:
                want_lp = out.log_probs is not None
            if not gen:
                break
            response_ids += gen
            response_mask += [1] * len(gen)
            if want_lp:
                logprobs += (list(out.log_probs or []) + [0.0] * len(gen))[: len(gen)]
            stats["turns"] += 1
            text = self.tokenizer.decode(gen, skip_special_tokens=False)
            capped = out.stop_reason == "length" or len(gen) >= sp["max_tokens"]
            calls = parse_calls(text)
            if capped:
                calls = closed_calls(calls, text)
            if not calls:
                stats["answered" if Q.ANSWER_OPEN in text else "ended_no_call"] = 1
                stats["capped_turn"] = int(capped)
                break

            stats["calls"] += len(calls)
            t1 = time.time()
            tool_texts: list[str] = []
            groups: list[tuple[int, str, list]] = []
            pending: list = []
            for name, params in calls:
                result, parts = await run_tool(name, params, get_id_map, deadline)
                if parts:
                    n_img, n_vid = _media_counts(parts)
                    p_img, p_vid = _media_counts(pending)
                    if len(images or []) + p_img + n_img > IMAGE_LIMIT or read_videos + p_vid + n_vid > VIDEO_LIMIT:
                        result, parts = {"error": f"{name}: media limit reached for this conversation."}, []
                    else:
                        groups.append((len(tool_texts), name, parts))
                        pending += parts
                tool_texts.append(rba.tool_message_text(json.dumps(result, ensure_ascii=False)))
            t_tool += time.time() - t1

            kept_parts, new_images, new_videos = [], [], []
            for index, name, parts in groups:
                try:
                    imgs, vids = await self._decode_media(parts)
                except ValueError as error:
                    if not _recoverable(error):
                        raise
                    tool_texts[index] = rba.tool_message_text(json.dumps(
                        {"status": "error", "message": f"{name}: media processing failed: {error}"},
                        ensure_ascii=False))
                    continue
                new_images += imgs
                new_videos += vids
                kept_parts += parts

            tail_video_runs = 0
            if kept_parts:
                media_text = Q.media_turn_text([{"type": "text", "text": rba.MEDIA_RESULTS_HEADER}] + kept_parts)
                tail_ids = self._encode_with_media(observation_tail(text, tool_texts, media_text),
                                                   new_images, new_videos, mm_kwargs)
                tail_video_runs = pad_runs(tail_ids, video_pad)
                if pad_runs(tail_ids, image_pad) != len(new_images) or bool(new_videos) != bool(tail_video_runs):
                    raise RuntimeError(f"media tail: {pad_runs(tail_ids, image_pad)} image runs for {len(new_images)} "
                                       f"images, {tail_video_runs} video runs for {len(new_videos)} videos")
            else:
                tail_ids = self.tokenizer(observation_tail(text, tool_texts), add_special_tokens=False)["input_ids"]
            if len(response_ids) + len(tail_ids) + MIN_TURN_TOKENS > budget:
                stats["truncated"] = 1
                break
            response_ids += tail_ids
            response_mask += [0] * len(tail_ids)
            if want_lp:
                logprobs += [0.0] * len(tail_ids)
            if new_images or new_videos:
                images = list(images or []) + new_images
                videos = list(videos or []) + new_videos
                video_runs += tail_video_runs
                read_videos += len(new_videos)

        all_ids = prompt_ids + response_ids
        if (pad_runs(all_ids, image_pad) != len(images or []) or pad_runs(all_ids, video_pad) != video_runs
                or bool(videos) != bool(video_runs)):
            raise RuntimeError(f"media conservation violated: {pad_runs(all_ids, image_pad)} image runs for "
                               f"{len(images or [])} images, {pad_runs(all_ids, video_pad)} video runs, expected {video_runs}")
        if images:
            mm["images"] = images
        if videos:
            mm["videos"] = videos

        extra = {}
        if self.config.distillation.distillation_loss.loss_mode == "delta_opd":
            extra = await episode_certify.annotate(self.tokenizer, response_ids, response_mask, stats, gold, item_id,
                                                   kwargs, parse_calls, closed_calls, TURN_CAP)
        cls = type(self)
        if cls._logged < LOG_FIRST_N:
            cls._logged += 1
            print(f"[online episode {cls._logged}/{LOG_FIRST_N}] item={item_id} " +
                  " ".join(f"{k}={v}" for k, v in stats.items()) +
                  f" resp_tokens={len(response_ids)} certified={extra.get(D.LLM_EQ_KEY, 'skipped')}"
                  f" gen_s={t_gen:.0f} tool_s={t_tool:.0f}", flush=True)

        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=response_mask,
            response_logprobs=logprobs if want_lp else None,
            multi_modal_data=mm,
            mm_processor_kwargs=mm_kwargs,
            num_turns=2 * stats["turns"] + 1,
            metrics={"generate_sequences": t_gen, "tool_calls": t_tool},
            extra_fields={"turn_scores": [], "tool_rewards": [], **extra},
        )
