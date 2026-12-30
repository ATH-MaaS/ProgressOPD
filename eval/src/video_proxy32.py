"""Decode a clip the way vLLM's OpenAI server decodes a `video_url`."""
from __future__ import annotations

import os
import tempfile
from typing import Any

import numpy as np

NUM_FRAMES = 32


class VideoDecodeError(ValueError):
    """The clip has no decodable frame."""


def vllm_frame_indices(total_frames: int, num_frames: int = NUM_FRAMES) -> list[int]:
    """`OpenCVVideoBackend` frame selection for `num_frames > 0, fps <= 0`."""
    if total_frames <= 0:
        raise VideoDecodeError("video decode failed: container reports 0 frames")
    n = max(1, min(int(num_frames), int(total_frames)))
    if n == total_frames:
        return list(range(total_frames))
    return np.linspace(0, total_frames - 1, n, dtype=int).tolist()


def _read_frames(cap, indices: list[int]) -> tuple[np.ndarray, list[int]]:
    """Sequential grab up to the last wanted index, retrieve the wanted ones, BGR -> RGB."""
    import cv2

    wanted = set(indices)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = np.empty((len(wanted), height, width, 3), dtype=np.uint8)
    got: list[int] = []
    i = 0
    for idx in range(max(indices) + 1):
        if not cap.grab():
            continue
        if idx in wanted:
            ok, frame = cap.retrieve()
            if ok:
                frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                got.append(idx)
                i += 1
    return frames[:i], got


def sample_like_vllm(source: str | os.PathLike | bytes, num_frames: int = NUM_FRAMES) -> tuple[np.ndarray, dict[str, Any]]:
    """`(frames uint8 [T, H, W, 3] RGB, metadata)` as vLLM's server would produce them."""
    import cv2

    tmp = None
    try:
        if isinstance(source, (bytes, bytearray)):
            fd, tmp = tempfile.mkstemp(suffix=".mp4", prefix="vllm_like_")
            with os.fdopen(fd, "wb") as fh:
                fh.write(source)
            path = tmp
        else:
            path = os.fspath(source)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise VideoDecodeError(f"video decode failed: cannot open {os.path.basename(str(path))}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            duration = total / fps if fps > 0 else 0.0
            frames, got = _read_frames(cap, vllm_frame_indices(total, num_frames))
        finally:
            cap.release()
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
    if not got:
        raise VideoDecodeError("video decode failed: no readable frame")
    meta = {"total_num_frames": total, "fps": fps, "duration": duration, "video_backend": "opencv",
            "frames_indices": got}
    return frames, meta
