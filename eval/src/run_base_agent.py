"""Run a Qwen agent on OmniGAIA-format items and score it."""
import argparse
import asyncio
import base64
import hashlib
import io
import json
import logging
import math
import mimetypes
import os
import re
import tempfile
import threading
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import httpx
import numpy as np
from openai import AsyncOpenAI

from config_loader import get_config, missing_keys
from tools.code_executor import code_executor, get_openai_function_code_executor
from tools.web_tools import get_openai_function_page_browser, get_openai_function_web_search, page_browser, web_search

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

try:
    from pydub import AudioSegment
except ImportError:
    AudioSegment = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("BaseAgent")

APP_CONFIG = get_config()
EVAL_ENDPOINT = APP_CONFIG["evaluation"]

SYSTEM_PROMPT = (
    "You are an omni-modal general AI assistant. Please answer the question "
    "provided to you based on the input image, audio, or video content.\n\n"
    "You should think step by step to answer the question. You may use "
    "available tools to assist with your analysis if needed.\n\n"
    "Please provide your final answer using this format: "
    "<answer>YOUR_ANSWER</answer>."
)

ACTIVE_PERCEPTION_PROMPT_NOTE = (
    '**Note:**\n'
    '- If there are segments in the input image/audio/video that are unclear '
    'to you, you should use the "read_image/read_audio/read_video" tool to '
    "examine them carefully to ensure you have correctly perceived the input "
    "media.\n"
)

FORCED_FINAL_ANSWER_PROMPT = (
    "You have reached the maximum tool-use turns. Stop calling tools and provide your final answer now. "
    "Return only one final answer in the format <answer>YOUR_ANSWER</answer>."
)

MEDIA_RESULTS_HEADER = "[Active-perception media results:]"
MAX_TOOL_RESULT_CHARS = 12000
READ_TOOLS = ("read_video", "read_audio", "read_image")

VIDEO_EXTS = (".mp4", ".mkv", ".avi", ".webm")
AUDIO_EXTS = (".wav", ".mp3", ".flac", ".m4a")

MAX_RETRIES = 5
RETRY_DELAY_BASE = 3

CATEGORY_ORDER = ["Geo.", "Tech.", "Hist.", "Fin.", "Sport", "Art", "Movie", "Sci.", "Food"]
CATEGORY_LABEL_MAP = {
    "Geo.": "Geography & Travel",
    "Tech.": "Technology",
    "Hist.": "History & Society",
    "Fin.": "Finance & Commerce",
    "Sport": "Sports",
    "Art": "Arts & Culture",
    "Movie": "Movies",
    "Sci.": "Science & Nature",
    "Food": "Food & Nutrition",
}


def media_kind(entry: Union[str, Dict[str, Any]]) -> str:
    """The kind of one media entry: its `type`, else image / audio / video by extension."""
    if isinstance(entry, dict):
        path, kind = entry.get("path") or "", entry.get("type") or ""
    else:
        path, kind = entry, ""
    if kind:
        return kind
    if path.endswith(VIDEO_EXTS):
        return "video"
    if path.endswith(AUDIO_EXTS):
        return "audio"
    return "image"


def resolve_path(path: str, data_root: str) -> str:
    if not path or os.path.isabs(path) or path.startswith(("http://", "https://", "data:")):
        return path
    resolved = os.path.join(data_root, path)
    if os.path.exists(resolved):
        return resolved
    if os.path.exists(path):
        return path
    return resolved


def resolve_media_items(item: Dict[str, Any], data_root: str) -> List[Dict[str, Any]]:
    """The item's `omni_modal_input` entries with their paths resolved against `data_root`."""
    return [{**inp, "path": resolve_path(inp["path"], data_root)}
            for inp in (item.get("omni_modal_input") or []) if "path" in inp]


def prepare_item(item: Dict[str, Any], data_root: str, asr: Optional["ASRManager"]) -> Tuple[str, list]:
    """(question text, media items) for one item, as sent to the agent."""
    question = item.get("question", "")
    if item.get("omni_modal_input"):
        media_items: list = resolve_media_items(item, data_root)
    else:
        media_items = OmniInfoManager(data_root).get_file_paths_for_item(item)

    file_paths = [resolve_path(f["path"], data_root) for f in item.get("file_input") or [] if "path" in f]
    if file_paths:
        question += "\n\nReferenced Files:\n" + "\n".join(file_paths)

    if asr is not None:
        kept, transcripts = [], []
        for itm in media_items:
            path = itm if isinstance(itm, str) else itm.get("path")
            if not path or not os.path.exists(path):
                kept.append(itm)
                continue
            kind = media_kind(itm)
            if kind == "audio":
                txt = asr.transcribe(path)
                if txt:
                    transcripts.append(f"[Audio Transcript - {os.path.basename(path)}]:\n{txt}")
            elif kind == "video":
                txt = asr.transcribe(path)
                if txt:
                    transcripts.append(f"[Video Audio Transcript - {os.path.basename(path)}]:\n{txt}")
                kept.append(itm)
            else:
                kept.append(itm)
        media_items = kept
        if transcripts:
            question += "\n\n" + "\n\n".join(transcripts)
    return question, media_items


def keyframe_note(n_frames: int, video_path: str, duration: Optional[float]) -> str:
    """The note placed before a video's key frames."""
    name = os.path.basename(video_path)
    if duration is None:
        return f"[The following {n_frames} images are key frames extracted from video: {name}]"
    return (
        f"[The following {n_frames} images are key frames uniformly sampled "
        f"from a {int(duration)}s video: {name}]"
    )


def probe_video_duration(video_path: str) -> Optional[float]:
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if total_frames <= 0 or fps <= 0:
            return None
        return total_frames / fps
    except Exception as e:
        logger.warning(f"[VideoFrames] Cannot read duration for {video_path}: {e}")
        return None


def tool_message_text(result_text: str) -> str:
    """A tool message's content: the JSON result, cut at MAX_TOOL_RESULT_CHARS."""
    if len(result_text) > MAX_TOOL_RESULT_CHARS:
        return result_text[:MAX_TOOL_RESULT_CHARS] + f"\n... [truncated, {len(result_text)} chars total]"
    return result_text


class AgentTools:
    """The tools called by name."""

    @staticmethod
    async def web_search(query: str) -> Any:
        return await web_search(query)

    @staticmethod
    async def page_browser(urls: Union[str, List[str]]) -> Any:
        if isinstance(urls, str):
            urls = [urls]
        return await page_browser(urls)

    @staticmethod
    async def code_executor(code: str) -> Any:
        return await code_executor(code)


TOOL_FUNCTIONS = {name: getattr(AgentTools, name) for name in ("web_search", "page_browser", "code_executor")}

OPENAI_TOOLS_SCHEMA = [
    get_openai_function_web_search(),
    get_openai_function_page_browser(),
    get_openai_function_code_executor(),
]


def get_openai_function_read_video() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "read_video",
            "description": "Reads a specific time segment of a video file to examine details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "video_id": {"type": "string", "description": "The video identifier or filename."},
                    "t_start": {"type": "integer", "description": "Start time in seconds."},
                    "t_end": {"type": "integer", "description": "End time in seconds."},
                },
                "required": ["video_id", "t_start", "t_end"],
            },
        },
    }


def get_openai_function_read_audio() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "read_audio",
            "description": "Reads a specific time segment of an audio file to listen to details.",
            "parameters": {
                "type": "object",
                "properties": {
                    "audio_id": {"type": "string", "description": "The audio identifier or filename."},
                    "t_start": {"type": "integer", "description": "Start time in seconds."},
                    "t_end": {"type": "integer", "description": "End time in seconds."},
                },
                "required": ["audio_id", "t_start", "t_end"],
            },
        },
    }


def get_openai_function_read_image() -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": "read_image",
            "description": (
                "Reads specific images to view them in detail. Optionally crop the image by "
                "providing a crop box [left, top, right, bottom]."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "image_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of image identifiers or filenames.",
                    },
                    "crop_box": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 4,
                        "maxItems": 4,
                        "description": "Optional. [left, top, right, bottom] crop coordinates.",
                    },
                },
                "required": ["image_ids"],
            },
        },
    }


def round_by_factor(number: int, factor: int) -> int:
    return round(number / factor) * factor


def ceil_by_factor(number: int, factor: int) -> int:
    return math.ceil(number / factor) * factor


def floor_by_factor(number: int, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(height: int, width: int, factor: int = 28, min_pixels: int = 56 * 56,
                 max_pixels: int = 1024 * 1024) -> Tuple[int, int]:
    """Dimensions divisible by `factor`, pixel count within bounds, aspect ratio kept."""
    if max(height, width) / min(height, width) > 200:
        return height, width
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = floor_by_factor(height / beta, factor)
        w_bar = floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def _keepalive_http_client(timeout: float) -> httpx.AsyncClient:
    """HTTP client with TCP keepalive."""
    import socket

    opts = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPALIVE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 15))
    elif hasattr(socket, "TCP_KEEPIDLE"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 15))
    if hasattr(socket, "TCP_KEEPINTVL"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 15))
    if hasattr(socket, "TCP_KEEPCNT"):
        opts.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 4))
    transport = httpx.AsyncHTTPTransport(retries=0, socket_options=opts)
    return httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(timeout, connect=30.0), trust_env=False)


def _decode_arguments(raw: Any) -> Dict[str, Any]:
    try:
        args = json.loads(raw) if isinstance(raw, str) else (raw or {})
    except Exception:
        args = {}
    return args if isinstance(args, dict) else {}


class QwenBaseAgent:
    def __init__(
        self,
        api_key: str,
        model: str,
        api_base_url: str,
        enable_active_perception: bool = True,
        request_timeout: int = 600,
        forced_final_timeout: int = 300,
        max_action_limit: int = 50,
        temperature: float = 0.7,
        video_max_frames: int = 16,
        data_root: str = "",
        transient_retries: int = MAX_RETRIES,
        transient_wait_max: int = 0,
    ):
        self.model = model
        self.enable_active_perception = enable_active_perception
        self.request_timeout = request_timeout
        self.forced_final_timeout = forced_final_timeout
        self.max_action_limit = max(1, int(max_action_limit))
        self.temperature = float(temperature)
        self.transient_retries = int(transient_retries)
        self.transient_wait_max = int(transient_wait_max)
        self.video_max_frames = max(4, int(video_max_frames))
        self.client = AsyncOpenAI(api_key=api_key, base_url=api_base_url,
                                  http_client=_keepalive_http_client(request_timeout))
        self.info_manager = OmniInfoManager(data_root)

    @staticmethod
    def _is_url(s: str) -> bool:
        return isinstance(s, str) and s.startswith(("http://", "https://", "data:"))

    def _to_data_url(self, path: str, default_mime: str) -> str:
        mime, _ = mimetypes.guess_type(path)
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        return f"data:{mime or default_mime};base64,{b64}"

    def _build_part(self, kind: str, source: str) -> Optional[Dict[str, Any]]:
        default_mimes = {"image": "image/jpeg", "audio": "audio/wav", "video": "video/mp4"}
        if self._is_url(source):
            url = source
        else:
            if not os.path.exists(source):
                logger.warning(f"{kind} file not found: {source}")
                return None
            url = self._to_data_url(source, default_mimes[kind])
        return {"type": f"{kind}_url", f"{kind}_url": {"url": url}}

    def extract_keyframes(self, video_path: str) -> List[Dict[str, Any]]:
        """Key frames of a video as JPEG `image_url` parts."""
        parts: List[Dict[str, Any]] = []
        if not os.path.exists(video_path):
            logger.warning(f"Video file not found for frame extraction: {video_path}")
            return parts
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return parts
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            if total_frames <= 0 or fps <= 0:
                cap.release()
                return parts
            duration = total_frames / fps
            nframes = min(self.video_max_frames, max(4, int(duration)))
            interval = max(1.0, duration / nframes)
            frame_interval = max(1, int(interval * fps))
            current_frame = 0
            while len(parts) < nframes and current_frame < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, current_frame)
                ret, frame = cap.read()
                if not ret:
                    break
                success, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if success:
                    b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
                    parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
                current_frame += frame_interval
            cap.release()
        except Exception as e:
            logger.error(f"[VideoFrames] Frame extraction failed for {video_path}: {e}")
        return parts

    @staticmethod
    def _normalize_media_id(media_id: Any) -> str:
        if media_id is None:
            return ""
        mid = str(media_id).strip()
        if mid.startswith("<") and mid.endswith(">") and len(mid) > 2:
            mid = mid[1:-1].strip()
        return mid

    @staticmethod
    def _parse_time_value(value: Any) -> Optional[float]:
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, str):
            v = value.strip()
            if not v or v.lower() in {"none", "null"}:
                return None
            if v.endswith("s"):
                v = v[:-1].strip()
            try:
                return float(v)
            except ValueError:
                return None
        return None

    @staticmethod
    def _register_media_id(media_id: str, path: str, mapping: Dict[str, str]) -> None:
        if not media_id:
            return
        if media_id not in mapping:
            mapping[media_id] = path
        if media_id.startswith(("image_", "audio_", "video_")):
            stripped = media_id.split("_", 1)[1]
            if stripped and stripped not in mapping:
                mapping[stripped] = path

    def _build_media_id_map(self, media_items: List[Union[str, Dict[str, Any]]]) -> Dict[str, str]:
        mapping: Dict[str, str] = {}
        for item in media_items:
            path = item.get("path") if isinstance(item, dict) else item
            if not path or self._is_url(path) or not os.path.exists(path):
                continue
            base = os.path.splitext(os.path.basename(path))[0]
            self._register_media_id(base, path, mapping)
            if isinstance(item, dict) and item.get("type"):
                self._register_media_id(f"{item['type']}_{base}", path, mapping)
        return mapping

    def _resolve_media_path(self, media_id: str, media_id_to_path: Dict[str, str]) -> Optional[str]:
        normalized = self._normalize_media_id(media_id)
        if not normalized:
            return None
        mapped_path = media_id_to_path.get(normalized)
        if mapped_path and os.path.exists(mapped_path):
            return mapped_path
        return self.info_manager.get_file_path(normalized)

    def _build_active_perception_tools_schema(self, media_items: list) -> List[Dict[str, Any]]:
        tools_schema = list(OPENAI_TOOLS_SCHEMA)
        kinds = set()
        for m in media_items:
            path = m.get("path") if isinstance(m, dict) else m
            if path and not self._is_url(path):
                kinds.add(media_kind(m))
        if "video" in kinds:
            tools_schema.append(get_openai_function_read_video())
        if "audio" in kinds:
            tools_schema.append(get_openai_function_read_audio())
        if "image" in kinds:
            tools_schema.append(get_openai_function_read_image())
        return tools_schema

    _MEDIA_EXTS = (
        ".mp4", ".mkv", ".avi", ".webm", ".mov",
        ".wav", ".mp3", ".flac", ".m4a", ".ogg",
        ".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp",
    )

    @staticmethod
    def _media_of_kind(kind: str, media_id_to_path: Dict[str, str]) -> List[Tuple[str, str]]:
        """[(canonical id, path)] of one kind, in media order, one per file."""
        seen: set = set()
        out: List[Tuple[str, str]] = []
        for key, path in media_id_to_path.items():
            if key.startswith(kind + "_") and path not in seen:
                seen.add(path)
                out.append((key, path))
        return out

    def _resolve_kind_ref(self, kind: str, requested: Any,
                          media_id_to_path: Dict[str, str]) -> Tuple[Optional[str], Optional[str], List[str]]:
        """(path, canonical id, available ids)."""
        items = self._media_of_kind(kind, media_id_to_path)
        if not items:
            return None, None, []
        if len(items) == 1:
            return items[0][1], items[0][0], [items[0][0]]
        available = [cid for cid, _ in items]
        req = self._normalize_media_id(requested)
        stem = req
        low = stem.lower()
        for ext in self._MEDIA_EXTS:
            if low.endswith(ext):
                stem = stem[: -len(ext)]
                break
        for cand in (req, stem):
            if not cand:
                continue
            path = self._resolve_media_path(cand, media_id_to_path)
            if path:
                cid = next((c for c, p in items if p == path), cand)
                return path, cid, available
        ordinal = stem[len(kind) + 1:] if stem.startswith(kind + "_") else stem
        if ordinal.isdigit():
            idx = int(ordinal)
            for cand in (idx - 1, idx):
                if 0 <= cand < len(items):
                    return items[cand][1], items[cand][0], available
        return None, None, available

    def _compress_video_segment(self, video_path: str, t_start: float, t_end: float,
                                max_frames: int = 128) -> Optional[Dict[str, Any]]:
        """The segment re-encoded at <=2 fps and <=256x256 pixels, as a `video_url` part."""
        if not os.path.exists(video_path):
            return None
        cap = None
        temp_video_path = None
        try:
            cap = cv2.VideoCapture(video_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if total_frames <= 0 or video_fps <= 0:
                return None
            start_frame = int(max(0.0, t_start) * video_fps)
            end_frame = min(int(max(t_start, t_end) * video_fps), total_frames)
            if start_frame >= end_frame:
                return None
            duration = (end_frame - start_frame) / video_fps
            target_fps = min(2.0, max_frames / duration) if duration > 0 else 2.0
            nframes = max(1, min(int(duration * target_fps), max_frames))
            sample_indices = np.linspace(start_frame, end_frame - 1, nframes, dtype=int)

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sample_indices[0]))
            ret, frame = cap.read()
            if not ret:
                return None
            height, width = frame.shape[:2]
            new_height, new_width = smart_resize(height, width, factor=28, min_pixels=16 * 16, max_pixels=256 * 256)

            fd, temp_video_path = tempfile.mkstemp(suffix=".mp4")
            os.close(fd)
            out = cv2.VideoWriter(temp_video_path, cv2.VideoWriter_fourcc(*"mp4v"), max(0.5, target_fps),
                                  (new_width, new_height))
            for idx in sample_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ret, frame = cap.read()
                if not ret:
                    continue
                if new_height != height or new_width != width:
                    frame = cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                out.write(frame)
            out.release()
            if not os.path.exists(temp_video_path) or os.path.getsize(temp_video_path) == 0:
                return None
            with open(temp_video_path, "rb") as f:
                b64_video = base64.b64encode(f.read()).decode("utf-8")
            return {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{b64_video}"}}
        except Exception as e:
            logger.error(f"Failed to compress video segment {video_path}: {e}")
            return None
        finally:
            if cap is not None:
                cap.release()
            if temp_video_path and os.path.exists(temp_video_path):
                try:
                    os.remove(temp_video_path)
                except Exception:
                    pass

    def _compress_audio_segment(self, audio_path: str, t_start: float, t_end: float) -> Optional[Dict[str, Any]]:
        if AudioSegment is None:
            return None
        try:
            audio = AudioSegment.from_file(audio_path).set_channels(1).set_frame_rate(16000)
            segment = audio[int(max(0.0, t_start) * 1000):int(max(t_start, t_end) * 1000)]
            if len(segment) > 300 * 1000:
                segment = segment[: 300 * 1000]
            buf = io.BytesIO()
            segment.export(buf, format="mp3")
            return self._build_part("audio", f"data:audio/mpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}")
        except Exception as e:
            logger.error(f"Audio compression failed for {audio_path}: {e}")
            return None

    def active_perception(self, fn_name: str, fn_args: Dict[str, Any],
                          media_id_to_path: Dict[str, str]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """read_video / read_audio / read_image: (tool result, media parts for the follow-up turn)."""
        media_parts: List[Dict[str, Any]] = []

        if fn_name == "read_video":
            requested_vid = fn_args.get("video_id")
            t_start = self._parse_time_value(fn_args.get("t_start")) or 0.0
            t_end = self._parse_time_value(fn_args.get("t_end"))
            path, vid, available = self._resolve_kind_ref("video", requested_vid, media_id_to_path)
            if not path:
                vid = self._normalize_media_id(requested_vid)
                if available:
                    return {"status": "error", "message": f"Video '{vid}' not found. Available video ids: {available}. Call read_video with one of these."}, media_parts
                return {"status": "error", "message": f"Video {vid} not found."}, media_parts
            if not path.endswith(VIDEO_EXTS):
                return {"status": "error", "message": f"Media {vid} is not a video file."}, media_parts
            cap = cv2.VideoCapture(path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            duration = total_frames / fps if fps > 0 else 0.0
            if duration <= 0:
                return {"status": "error", "message": f"Video {vid} has invalid metadata."}, media_parts
            real_end = t_end if t_end is not None else duration
            real_end = min(duration, max(t_start + 0.5, real_end))
            if real_end <= t_start:
                return {"status": "error", "message": "Invalid video segment range."}, media_parts
            segment_part = self._compress_video_segment(path, t_start=t_start, t_end=real_end)
            if not segment_part:
                return {"status": "error", "message": "Could not extract video segment."}, media_parts
            segment_id = f"{vid}_segment_{t_start:.2f}_{real_end:.2f}"
            media_info = (
                f"Media ID: {segment_id}\n"
                f"Media Type: Video Segment\n"
                f"Segment Duration: {real_end - t_start:.2f}s (from {t_start:.2f}s to {real_end:.2f}s)"
            )
            media_parts.extend([{"type": "text", "text": media_info}, segment_part])
            return {"status": "success", "message": f"Video segment loaded. Assigned Media ID: {segment_id}"}, media_parts

        if fn_name == "read_audio":
            requested_aid = fn_args.get("audio_id")
            t_start = self._parse_time_value(fn_args.get("t_start")) or 0.0
            t_end = self._parse_time_value(fn_args.get("t_end"))
            path, aid, available = self._resolve_kind_ref("audio", requested_aid, media_id_to_path)
            if not path:
                aid = self._normalize_media_id(requested_aid)
                if available:
                    return {"status": "error", "message": f"Audio '{aid}' not found. Available audio ids: {available}. Call read_audio with one of these."}, media_parts
                return {"status": "error", "message": f"Audio {aid} not found."}, media_parts
            if not path.endswith(AUDIO_EXTS + VIDEO_EXTS):
                return {"status": "error", "message": f"Media {aid} does not support audio reading."}, media_parts
            real_end = t_end
            if AudioSegment is not None:
                try:
                    audio_len_s = len(AudioSegment.from_file(path)) / 1000.0
                    if real_end is None:
                        real_end = audio_len_s
                    real_end = min(audio_len_s, max(t_start + 0.5, real_end))
                except Exception:
                    if real_end is None:
                        real_end = t_start + 30.0
            elif real_end is None:
                real_end = t_start + 30.0
            if real_end <= t_start:
                return {"status": "error", "message": "Invalid audio segment range."}, media_parts
            segment_part = self._compress_audio_segment(path, t_start=t_start, t_end=real_end)
            if not segment_part:
                return {"status": "error", "message": "Could not extract audio segment."}, media_parts
            segment_id = f"{aid}_segment_{t_start:.2f}_{real_end:.2f}"
            media_info = (
                f"Media ID: {segment_id}\n"
                f"Media Type: Audio Segment\n"
                f"Segment Duration: {real_end - t_start:.2f}s (from {t_start:.2f}s to {real_end:.2f}s)"
            )
            media_parts.extend([{"type": "text", "text": media_info}, segment_part])
            return {"status": "success", "message": f"Audio segment loaded. Assigned Media ID: {segment_id}"}, media_parts

        if fn_name == "read_image":
            image_ids = fn_args.get("image_ids", [])
            if isinstance(image_ids, str):
                image_ids = [image_ids]
            crop_box = fn_args.get("crop_box")
            if not isinstance(crop_box, list) or len(crop_box) != 4:
                crop_box = None
            images_of_kind = self._media_of_kind("image", media_id_to_path)
            n_imgs = len(images_of_kind)
            if not images_of_kind:
                return {"status": "error", "message": "This item has no image inputs."}, media_parts
            targets: List[Tuple[str, str, int]] = []
            if n_imgs == 1:
                targets = [(images_of_kind[0][0], images_of_kind[0][1], 1)]
            else:
                seen_paths: set = set()
                for iid in (image_ids or []):
                    match = re.search(r"\d+", str(iid))
                    if not match:
                        continue
                    k = int(match.group(0))
                    if 1 <= k <= n_imgs:
                        cid, path = images_of_kind[k - 1]
                        if path not in seen_paths:
                            seen_paths.add(path)
                            targets.append((cid, path, k))
                if not targets:
                    return {"status": "error", "message": (
                        f"This item shows {n_imgs} images, numbered 1 to {n_imgs} in the order presented. "
                        f"Call read_image with image_ids=[k] where k is the image number you want "
                        f"(e.g. [2] for the second image)."
                    )}, media_parts
            loaded_ids = []
            for iid, path, ordinal in targets:
                img = cv2.imread(path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                detail_id = f"{iid}_detail"
                type_desc = "Image Detail"
                if crop_box:
                    x1, y1, x2, y2 = [int(v) for v in crop_box]
                    x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
                    y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
                    if x2 > x1 and y2 > y1:
                        img = img[y1:y2, x1:x2]
                        h, w = img.shape[:2]
                        detail_id = f"{iid}_crop_{x1}_{y1}_{x2}_{y2}"
                        type_desc = f"Image Crop (Box: {x1},{y1},{x2},{y2})"
                ok, buf = cv2.imencode(".jpg", img)
                if not ok:
                    continue
                image_part = self._build_part("image", f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}")
                if not image_part:
                    continue
                ord_note = f" (image {ordinal} of {n_imgs})" if n_imgs > 1 else ""
                media_info = f"Media ID: {detail_id}{ord_note}\nMedia Type: {type_desc}\nResolution: {w}x{h}"
                media_parts.extend([{"type": "text", "text": media_info}, image_part])
                loaded_ids.append(detail_id)
            if loaded_ids:
                return {"status": "success", "message": f"Images loaded. Assigned Media IDs: {loaded_ids}"}, media_parts
            return {"status": "error", "message": "No images found."}, media_parts

        return {"status": "error", "message": f"Unsupported active perception tool: {fn_name}"}, media_parts

    async def execute_tool(self, fn_name: str, args: Dict[str, Any],
                           media_id_to_path: Dict[str, str]) -> Tuple[str, List[Dict[str, Any]]]:
        """One tool call: (JSON result text, media parts for the follow-up user turn)."""
        media_parts: List[Dict[str, Any]] = []
        if self.enable_active_perception and fn_name in READ_TOOLS:
            tool_result, media_parts = await asyncio.get_running_loop().run_in_executor(
                None, self.active_perception, fn_name, args, media_id_to_path)
        elif fn_name in TOOL_FUNCTIONS:
            tool_result = {}
            for attempt in range(3):
                try:
                    tool_result = await TOOL_FUNCTIONS[fn_name](**args)
                    if not tool_result and attempt < 2:
                        await asyncio.sleep(1)
                        continue
                    break
                except Exception as e:
                    if attempt < 2:
                        await asyncio.sleep(1)
                    else:
                        tool_result = {"error": str(e)}
        else:
            tool_result = {"error": f"Tool {fn_name} not found."}
        return json.dumps(tool_result, ensure_ascii=False), media_parts

    def build_first_turn(self, question: str, media_items: list) -> Tuple[list, list, Dict[str, str]]:
        """(messages, tool schemas, media id map) of the first request."""
        content_parts = []
        media_id_to_path = self._build_media_id_map(media_items)
        for item in media_items:
            path = item.get("path") if isinstance(item, dict) else item
            if not path:
                continue
            kind = media_kind(item)
            if kind == "video":
                frame_parts = self.extract_keyframes(path)
                if frame_parts:
                    content_parts.append({"type": "text", "text": keyframe_note(len(frame_parts), path,
                                                                               probe_video_duration(path))})
                    content_parts.extend(frame_parts)
                else:
                    logger.warning(f"[VideoFrames] Failed to extract frames, skipping video: {path}")
            else:
                part = self._build_part("audio" if kind == "audio" else "image", path)
                if part:
                    content_parts.append(part)
        if question:
            content_parts.append({"type": "text", "text": question})

        system_prompt = SYSTEM_PROMPT
        tools_schema = OPENAI_TOOLS_SCHEMA
        if self.enable_active_perception:
            tools_schema = self._build_active_perception_tools_schema(media_items)
            system_prompt = f"{system_prompt}\n\n{ACTIVE_PERCEPTION_PROMPT_NOTE}"
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content_parts},
        ]
        return messages, tools_schema, media_id_to_path

    @staticmethod
    def _extra_body(**base: Any) -> Dict[str, Any]:
        return {**base, "chat_template_kwargs": {"enable_thinking": False}}

    async def run(self, question: str, media_items: list, semaphore: Optional[asyncio.Semaphore] = None) -> Dict[str, Any]:
        messages, tools_schema, media_id_to_path = await asyncio.get_running_loop().run_in_executor(
            None, self.build_first_turn, question, media_items)
        all_tool_calls: List[Dict[str, Any]] = []
        current_turn = 0
        transient_errors = 0
        while current_turn < self.max_action_limit:
            current_turn += 1
            logger.info(f"Turn {current_turn}...")
            try:
                response = await self._step(messages, semaphore, all_tool_calls, media_id_to_path, tools_schema)
                if response is not None:
                    response["messages"] = messages
                    return response
                transient_errors = 0
            except Exception as e:
                low = str(e).lower()
                is_transient = any(k in low for k in ["connection error", "connection reset", "timeout", "timed out",
                                                      "read timed out", "apitimeout", "502", "503", "504"])
                if is_transient and transient_errors < self.transient_retries:
                    transient_errors += 1
                    wait_sec = 10 + transient_errors * 5
                    if self.transient_wait_max > 0:
                        wait_sec = min(wait_sec, self.transient_wait_max)
                    logger.warning(f"Transient error ({transient_errors}/{self.transient_retries}): {e}. "
                                   f"Retrying in {wait_sec}s...")
                    await asyncio.sleep(wait_sec)
                    current_turn -= 1
                    continue
                logger.error(f"Error in agent loop: {e}")
                return {"output": f"Error: {str(e)}", "tool_calls": all_tool_calls, "messages": messages}
        return await self._force_final_answer(messages, all_tool_calls, semaphore=semaphore)

    async def _step(self, messages: list, semaphore: Optional[asyncio.Semaphore], all_tool_calls: list,
                    media_id_to_path: Dict[str, str], tools_schema: list) -> Optional[Dict[str, Any]]:
        """One request."""
        async def request():
            return await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools_schema,
                tool_choice="auto",
                max_tokens=20480,
                timeout=self.request_timeout,
                temperature=self.temperature,
                top_p=0.95,
                extra_body=self._extra_body(top_k=20, repetition_penalty=1.05),
            )

        if semaphore:
            async with semaphore:
                response = await request()
        else:
            response = await request()

        msg = response.choices[0].message
        content = msg.content or ""
        native_calls = getattr(msg, "tool_calls", None) or []
        reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
        if not content.strip() and not native_calls and reasoning:
            messages.append({"role": "assistant", "content": ""})
            return None

        if native_calls:
            messages.append({
                "role": "assistant",
                "content": content or "",
                "tool_calls": [{"id": tc.id, "type": "function",
                                "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                               for tc in native_calls],
            })
            results = await asyncio.gather(*[
                self.execute_tool(tc.function.name, _decode_arguments(tc.function.arguments), media_id_to_path)
                for tc in native_calls])
            extra_media: List[Dict[str, Any]] = []
            for tc, (result_text, media_parts) in zip(native_calls, results):
                all_tool_calls.append({"id": tc.id, "function": {"name": tc.function.name,
                                                                 "arguments": tc.function.arguments}})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": tool_message_text(result_text)})
                extra_media.extend(media_parts)
            if extra_media:
                messages.append({"role": "user", "content": [{"type": "text", "text": MEDIA_RESULTS_HEADER}] + extra_media})
            return None

        if content:
            messages.append({"role": "assistant", "content": content})
            return {"output": content, "tool_calls": all_tool_calls}
        return {"output": "Error: Empty response from model.", "tool_calls": all_tool_calls}

    async def _force_final_answer(self, messages: list, all_tool_calls: list,
                                  semaphore: Optional[asyncio.Semaphore] = None) -> Dict[str, Any]:
        forced_user_msg = {"role": "user", "content": [{"type": "text", "text": FORCED_FINAL_ANSWER_PROMPT}]}

        async def request():
            return await self.client.chat.completions.create(
                model=self.model,
                messages=messages + [forced_user_msg],
                max_tokens=4096,
                timeout=self.forced_final_timeout,
                temperature=0.2,
                top_p=0.9,
                extra_body=self._extra_body(top_k=20, repetition_penalty=1.05),
            )

        try:
            if semaphore:
                async with semaphore:
                    response = await request()
            else:
                response = await request()
            content = response.choices[0].message.content or "Max turns reached without final answer."
            messages.append(forced_user_msg)
            messages.append({"role": "assistant", "content": [{"type": "text", "text": content}]})
            return {"output": content, "tool_calls": all_tool_calls, "messages": messages}
        except Exception as e:
            logger.error(f"Forced final answer failed: {e}")
            return {"output": "Max turns reached without final answer.", "tool_calls": all_tool_calls, "messages": messages}

    async def close(self):
        await self.client.close()


class ASRManager:
    """Transcripts are cached per file (absolute path + size) under `cache_dir`."""

    def __init__(self, cache_dir: str = "cache/audio_asr"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.lock = threading.Lock()
        self._ready = False

    def _load(self):
        with self.lock:
            if self._ready:
                return
            import dashscope

            dashscope.api_key = os.environ.get("DASHSCOPE_API_KEY", "")
            self._ready = True

    def get_cache_path(self, file_path: str) -> str:
        try:
            key = f"{os.path.abspath(file_path)}_{os.stat(file_path).st_size}"
        except Exception:
            key = f"{file_path}"
        return os.path.join(self.cache_dir, f"{hashlib.md5(key.encode('utf-8')).hexdigest()}.json")

    def transcribe(self, file_path: str, max_retries: int = 5, retry_delay: int = 10) -> str:
        cache_path = self.get_cache_path(file_path)
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "r", encoding="utf-8") as f:
                    return json.load(f).get("text", "")
            except Exception as e:
                logger.warning(f"Failed to read cache {cache_path}: {e}")

        if self._has_no_audio_stream(file_path):
            self._write_cache(cache_path, {"text": "", "path": file_path, "no_audio": True})
            return ""

        self._load()
        upload_path = self._extract_audio_for_upload(file_path) if os.path.getsize(file_path) > 145 * 1024 * 1024 else None
        try:
            for attempt in range(1, max_retries + 1):
                result = self._transcribe_once(file_path, attempt, max_retries, upload_path=upload_path)
                if result is not None:
                    return result
                if attempt < max_retries:
                    import time as _time
                    _time.sleep(retry_delay)
            return f"[ASR Error: failed after {max_retries} attempts for {os.path.basename(file_path)}]"
        finally:
            if upload_path and os.path.exists(upload_path):
                try:
                    os.remove(upload_path)
                except OSError:
                    pass

    @staticmethod
    def _write_cache(cache_path: str, payload: Dict[str, Any]) -> None:
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
        except Exception as e:
            logger.warning(f"Failed to write ASR cache {cache_path}: {e}")

    @staticmethod
    def _has_no_audio_stream(file_path: str) -> bool:
        """True only when ffprobe positively confirms there is no audio stream."""
        import shutil
        import subprocess

        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            return False
        try:
            r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type",
                                "-of", "csv=p=0", file_path], capture_output=True, text=True, timeout=30)
            return r.returncode == 0 and not r.stdout.strip()
        except Exception:
            return False

    @staticmethod
    def _extract_audio_for_upload(file_path: str) -> Optional[str]:
        import shutil
        import subprocess

        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return None
        fd, tmp_path = tempfile.mkstemp(suffix=".mp3", prefix="asr_audio_")
        os.close(fd)
        try:
            r = subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", file_path, "-vn", "-ac", "1", "-ar", "16000",
                                "-b:a", "64k", tmp_path], capture_output=True, text=True, timeout=600)
            if r.returncode == 0 and os.path.getsize(tmp_path) > 100:
                return tmp_path
        except Exception as e:
            logger.warning(f"[ASR] Audio extraction failed for {file_path}: {e}")
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        return None

    def _transcribe_once(self, file_path: str, attempt: int = 1, max_retries: int = 1,
                         upload_path: Optional[str] = None) -> Optional[str]:
        """One upload -> transcribe -> collect round."""
        from http import HTTPStatus
        from urllib import request as urllib_request

        from dashscope import Files
        from dashscope.audio.asr import Transcription

        cache_path = self.get_cache_path(file_path)
        file_id = None
        try:
            upload_result = Files.upload(file_path=os.path.abspath(upload_path or file_path), purpose="file-extract")
            if upload_result.status_code != 200:
                raise RuntimeError(f"File upload failed: {upload_result}")
            uploaded_files = upload_result.output.get("uploaded_files", [])
            if not uploaded_files:
                raise RuntimeError(f"No files in upload result: {upload_result}")
            file_id = uploaded_files[0].get("file_id")
            file_info = Files.get(file_id)
            if file_info.status_code != 200 or not file_info.output.get("url"):
                raise RuntimeError(f"Failed to get file URL: {file_info}")

            task_response = Transcription.async_call(model="fun-asr", file_urls=[file_info.output["url"]],
                                                     language_hints=["zh", "en"])
            if not task_response or task_response.status_code != 200 or not task_response.output:
                raise RuntimeError(f"Transcription.async_call failed: {task_response}")
            transcription_response = Transcription.wait(task=task_response.output.task_id)
            if transcription_response.status_code != HTTPStatus.OK:
                raise RuntimeError("Transcription failed: " + (
                    transcription_response.output.message if transcription_response.output else "unknown"))

            all_text, no_speech = [], False
            for transcription in transcription_response.output.get("results", []):
                if transcription.get("subtask_status") == "SUCCEEDED":
                    result = json.loads(urllib_request.urlopen(transcription["transcription_url"]).read().decode("utf8"))
                    if "transcripts" in result:
                        all_text.extend(t["text"] for t in result["transcripts"] if "text" in t)
                    elif "transcript" in result:
                        all_text.append(result["transcript"])
                    else:
                        all_text.append(json.dumps(result, ensure_ascii=False))
                else:
                    msg = str(transcription.get("message", "")).lower()
                    code = str(transcription.get("code", "")).lower()
                    if "no audio" in msg or "no_words" in code or "no words" in msg or "have_no_words" in msg:
                        no_speech = True
            if all_text:
                text = "\n".join(all_text)
            elif no_speech:
                text = ""
            else:
                raise RuntimeError("No successful transcription results")
            self._write_cache(cache_path, {"text": text, "path": file_path})
            return text
        except Exception as e:
            logger.error(f"[ASR] Failed for {file_path} (attempt {attempt}/{max_retries}): {e}")
            return None
        finally:
            if file_id:
                try:
                    Files.delete(file_id)
                except Exception:
                    pass


class OmniInfoManager:
    """Find `<image_...>` / `<audio_...>` / `<video_...>` media under the data root."""

    EXTENSIONS = {
        "video": [".mp4", ".mkv", ".avi", ".webm"],
        "audio": [".wav", ".mp3", ".flac", ".m4a"],
        "image": [".jpg", ".jpeg", ".png"],
    }

    def __init__(self, data_root: str = ""):
        self.base_dirs = {kind: [os.path.join(data_root, f"{kind}s"), os.path.join(data_root, kind)] if data_root else []
                          for kind in ("video", "audio", "image")}

    @staticmethod
    def _find_file(base_dirs: List[str], raw_id: str, extensions: List[str]) -> Optional[str]:
        for base_dir in base_dirs:
            if os.path.exists(os.path.join(base_dir, raw_id)):
                return os.path.join(base_dir, raw_id)
            for ext in extensions:
                if os.path.exists(os.path.join(base_dir, raw_id + ext)):
                    return os.path.join(base_dir, raw_id + ext)
        return None

    @staticmethod
    def _clean_id(media_id: str) -> str:
        s = re.sub(r"[<>]", "", media_id)
        for p in ("video_", "audio_", "image_"):
            if s.startswith(p):
                return s[len(p):]
        return s

    def get_file_path(self, media_id: str) -> Optional[str]:
        raw_id = self._clean_id(media_id)
        if not raw_id:
            return None
        for kind in ("image", "audio", "video"):
            if kind in media_id:
                found = self._find_file(self.base_dirs[kind], raw_id, self.EXTENSIONS[kind])
                if found:
                    return found
        return None

    def get_file_paths_for_item(self, item: Dict[str, Any]) -> List[str]:
        paths = []
        for mid in re.findall(r"<((?:image|audio|video)_[^>]+)>", item["question"]):
            path = self.get_file_path(mid)
            if path:
                paths.append(path)
            else:
                logger.warning(f"File path not found for Media ID in question: {mid}")
        return list(set(paths))


_EVAL_HTTP_CLIENT: Optional[httpx.AsyncClient] = None


def normalize_text(s: Any) -> str:
    if not s:
        return ""
    s = str(s).lower().replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return " ".join(s.split())


async def check_equivalence(question: str, predicted: str, standard: str, eval_timeout: int = 120) -> Tuple[bool, str]:
    """LLM judge."""
    global _EVAL_HTTP_CLIENT
    if not predicted:
        return False, "No prediction provided."
    prompt = f"""Please determine if the model correctly predicted the answer.
Question: {question}
Model Predicted Answer: {predicted}
Labeled Answer: {standard}
Return 'Correct' if the model's prediction is completely accurate, otherwise return 'Incorrect'. Provide only this single word response."""
    if _EVAL_HTTP_CLIENT is None:
        _EVAL_HTTP_CLIENT = httpx.AsyncClient(timeout=3600, trust_env=False)
    client = AsyncOpenAI(api_key=EVAL_ENDPOINT["api_key"], base_url=EVAL_ENDPOINT["base_url"], http_client=_EVAL_HTTP_CLIENT)
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.chat.completions.create(
                model=EVAL_ENDPOINT["model"],
                messages=[{"role": "user", "content": prompt}],
                max_tokens=40960,
                extra_body={"chat_template_kwargs": {"thinking": False}},
                timeout=eval_timeout,
            )
            full_content = response.choices[0].message.content or ""
            content = full_content.split("</think>")[-1].strip() if "</think>" in full_content else full_content
            return "Incorrect" not in content, full_content
        except Exception as e:
            logger.error(f"Eval Request Failed (Attempt {attempt+1}): {e}")
            if attempt < MAX_RETRIES - 1:
                await asyncio.sleep(RETRY_DELAY_BASE * (2 ** attempt))
    return False, f"Eval Request Failed after {MAX_RETRIES} attempts."


def calculate_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Accuracy over scorable items (`scorable` not False and `em_score` present)."""
    if not results:
        return {"count": 0, "scored_count": 0, "em": 0.0, "llm_equal": 0.0, "avg_tool_calls": 0.0, "non_empty_ratio": 0.0}
    count = len(results)
    scored = [r for r in results if r.get("scorable", True) is not False and r.get("em_score") is not None]
    n_scored = len(scored)

    def is_correct(val):
        if isinstance(val, bool):
            return val
        if isinstance(val, (int, float)):
            return val > 0
        return False

    return {
        "count": count,
        "scored_count": n_scored,
        "em": sum(r.get("em_score", 0) for r in scored) / n_scored if n_scored else 0.0,
        "llm_equal": sum(1 for r in scored if is_correct(r.get("llm_equal"))) / n_scored if n_scored else 0.0,
        "avg_tool_calls": sum(r.get("tool_call_num", 0) for r in results) / count,
        "non_empty_ratio": sum(1 for r in results if r.get("predicted_answer")) / count,
    }


def calculate_category_metrics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {short: calculate_metrics([r for r in results if r.get("category") == CATEGORY_LABEL_MAP[short]])
            for short in CATEGORY_ORDER}


def _truncate_large_data(obj):
    """Replace data URLs longer than 1000 chars in saved messages."""
    if isinstance(obj, dict):
        return {k: ("<data_url_truncated>" if k == "url" and isinstance(v, str) and v.startswith("data:") and len(v) > 1000
                    else _truncate_large_data(v)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_truncate_large_data(x) for x in obj]
    return obj


async def main():
    parser = argparse.ArgumentParser(description="Run a Qwen agent on OmniGAIA-format items.")
    parser.add_argument("--input_file", required=True, help="JSON list of items (id, question, answer, omni_modal_input)")
    parser.add_argument("--data_root", required=True, help="root the items' relative media paths resolve against")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--api_base_url", required=True, help="OpenAI-compatible endpoint serving the model")
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--api_key", default="EMPTY")
    parser.add_argument("--asr_cache_dir", default="cache/audio_asr")
    parser.add_argument("--max_items", type=int, default=None)
    parser.add_argument("--concurrent_limit", type=int, default=40)
    parser.add_argument("--max_action_limit", type=int, default=50, help="tool turns before the forced final answer")
    parser.add_argument("--temperature", type=float, default=0.7, help="sampling temperature of the tool turns")
    parser.add_argument("--request_timeout", type=int, default=600)
    parser.add_argument("--forced_final_timeout", type=int, default=300)
    parser.add_argument("--item_timeout", type=int, default=36000)
    parser.add_argument("--eval_timeout", type=int, default=120)
    parser.add_argument("--transient_retries", type=int, default=MAX_RETRIES,
                        help="retries of a model request that failed with a connection error or timeout")
    parser.add_argument("--transient_wait_max", type=int, default=0,
                        help="cap in seconds on the wait before each such retry (0: no cap)")
    parser.add_argument("--skip_eval", action="store_true", help="score by exact match only")
    args = parser.parse_args()

    for env_name in missing_keys():
        logger.warning(f"{env_name} is not set; calls that need it will fail")
    if not os.path.isdir(args.data_root):
        raise SystemExit(f"--data_root {args.data_root} is not a directory")
    with open(args.input_file, "r", encoding="utf-8") as f:
        items = json.load(f)
    if not isinstance(items, list):
        items = [items]
    if args.max_items:
        items = items[: args.max_items]

    agent = QwenBaseAgent(
        api_key=args.api_key, model=args.model_name, api_base_url=args.api_base_url,
        enable_active_perception=True, request_timeout=args.request_timeout,
        forced_final_timeout=args.forced_final_timeout, max_action_limit=args.max_action_limit,
        temperature=args.temperature, data_root=args.data_root,
        transient_retries=args.transient_retries, transient_wait_max=args.transient_wait_max,
    )
    asr = ASRManager(args.asr_cache_dir)
    semaphore = asyncio.Semaphore(args.concurrent_limit)

    audio_paths = set()
    for item in items:
        for m in resolve_media_items(item, args.data_root):
            if media_kind(m) in ("audio", "video") and os.path.exists(m["path"]):
                audio_paths.add(m["path"])
    if audio_paths:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        logger.info(f"ASR: {len(audio_paths)} files")
        with ThreadPoolExecutor(max_workers=min(30, len(audio_paths))) as executor:
            futures = [executor.submit(asr.transcribe, p) for p in sorted(audio_paths)]
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                logger.info(f"ASR {done}/{len(futures)}")

    output_dir = os.path.join(args.output_dir, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(output_dir, exist_ok=True)
    incremental_path = os.path.join(output_dir, "incremental.jsonl")
    save_lock = threading.Lock()
    print(f"Output directory: {output_dir}")

    def base_record(item: Dict[str, Any], question: str) -> Dict[str, Any]:
        return {
            "id": item.get("id"),
            "question": question,
            "omni_modal_input": item.get("omni_modal_input"),
            "category": item.get("category"),
            "answer": item.get("answer", ""),
            "Level": item.get("Level"),
            "scorable": item.get("scorable", True) is not False,
        }

    async def process_item(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        question, media_items = await asyncio.get_running_loop().run_in_executor(
            None, prepare_item, item, args.data_root, asr)
        if not question:
            return None
        result_dict = await agent.run(question, media_items=media_items, semaphore=semaphore)
        agent_output = result_dict["output"]

        matches = re.findall(r"<answer>(.*?)</answer>", agent_output, re.DOTALL)
        predicted_answer = matches[-1].strip() if matches else " ".join(agent_output.split()[-20:])
        eval_predicted_text = predicted_answer or re.sub(r"<think>.*?</think>", "", agent_output, flags=re.DOTALL).strip()

        ground_truth = item.get("answer", "")
        record = base_record(item, question)
        if record["scorable"]:
            refs = item.get("reference_answers")
            if not isinstance(refs, list) or not refs:
                refs = [ground_truth]
            refs = [str(a) for a in refs if str(a).strip()] or [str(ground_truth)]
            em_score = int(any(normalize_text(predicted_answer) == normalize_text(a) for a in refs))
            standard = str(ground_truth) if len(refs) == 1 else \
                "Any one of these labeled answers is acceptable:\n- " + "\n- ".join(refs)
            if args.skip_eval:
                llm_equal, llm_eval_response = em_score == 1, "LLM evaluation skipped by --skip_eval."
            elif not predicted_answer:
                llm_equal, llm_eval_response = False, "Predicted answer is empty, skipping LLM evaluation."
            elif em_score == 1:
                llm_equal, llm_eval_response = True, "EM is 1, skipping LLM evaluation."
            else:
                llm_equal, llm_eval_response = await check_equivalence(question, eval_predicted_text, standard,
                                                                       eval_timeout=args.eval_timeout)
            llm_score = int(llm_equal)
        else:
            refs, em_score, llm_score = [], None, None
            llm_eval_response = "Evaluation skipped: source benchmark provides no labeled answer."
        record.update({
            "reference_answers": refs,
            "tool_call_num": len(result_dict["tool_calls"]),
            "predicted_answer": predicted_answer,
            "em_score": em_score,
            "llm_equal": llm_score,
            "llm_eval_response": llm_eval_response,
            "messages": _truncate_large_data(result_dict.get("messages", [])),
        })
        return record

    async def process_item_safe(item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        try:
            result = await asyncio.wait_for(process_item(item), timeout=args.item_timeout)
        except Exception as e:
            reason = f"Item timeout after {args.item_timeout} seconds." if isinstance(e, asyncio.TimeoutError) \
                else f"Crashed: {type(e).__name__}: {e}"
            logger.error(f"Item {item.get('id')}: {reason}")
            result = base_record(item, item.get("question", ""))
            result.update({"tool_call_num": 0, "predicted_answer": "",
                           "em_score": 0 if result["scorable"] else None,
                           "llm_equal": 0 if result["scorable"] else None,
                           "llm_eval_response": reason, "messages": []})
        if result is not None:
            with save_lock:
                with open(incremental_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
        return result

    try:
        tasks = [process_item_safe(item) for item in items]
        if tqdm:
            pbar = tqdm(total=len(tasks))

            async def tick(task):
                res = await task
                pbar.update(1)
                return res

            results = await asyncio.gather(*[tick(t) for t in tasks])
            pbar.close()
        else:
            results = await asyncio.gather(*tasks)
        results = [r for r in results if r is not None]

        overall = calculate_metrics(results)
        metrics = {
            "overall": overall,
            "by_level": {lv: calculate_metrics([r for r in results if r.get("Level") == lv])
                         for lv in ("Easy", "Medium", "Hard")},
            "by_category": calculate_category_metrics(results),
        }
        tag = f"em{overall['em']:.4f}_llmeq{overall['llm_equal']:.4f}"
        with open(os.path.join(output_dir, f"results_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(output_dir, f"metrics_{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        print(f"items={overall['count']} scored={overall['scored_count']} "
              f"EM={overall['em']:.4f} LLM_Eq={overall['llm_equal']:.4f} "
              f"avg_tool_calls={overall['avg_tool_calls']:.2f} non_empty={overall['non_empty_ratio']:.4f}")
    finally:
        await agent.close()
        if _EVAL_HTTP_CLIENT is not None:
            await _EVAL_HTTP_CLIENT.aclose()


if __name__ == "__main__":
    asyncio.run(main())
    os._exit(0)
