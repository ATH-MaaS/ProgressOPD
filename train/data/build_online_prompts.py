"""Build the first-turn training parquet for online Δ-OPD."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_EVAL_SRC = os.path.join(_REPO, "eval", "src")
if _EVAL_SRC not in sys.path:
    sys.path.insert(0, _EVAL_SRC)

import run_base_agent as rba

AGENT_NAME = "online_tool_agent"
TOOLS_COLUMN = "tools_json"
OLD_NOTE = re.compile(r"\[The following (?P<n>\d+) images are key frames extracted from video: (?P<name>[^\]]+)\]")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if p.get("type") == "text")
    return ""


def media_kind(entry) -> str:
    t = (entry.get("type") or "").lower()
    if t in ("video", "image", "audio"):
        return t
    ext = Path(entry.get("path", "")).suffix.lower()
    if ext in (".mp4", ".mkv", ".webm", ".mov"):
        return "video"
    if ext in (".wav", ".mp3", ".m4a", ".flac"):
        return "audio"
    return "image"


def extract_frames(video_path: Path, out_dir: Path, max_frames: int = 16) -> list:
    """Uniformly spaced key frames of a video, saved as JPEG."""
    import cv2

    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if total_frames <= 0 or fps <= 0:
        cap.release()
        return []
    nframes = min(max_frames, max(4, int(total_frames / fps)))
    paths, current, idx = [], 0.0, 0
    while len(paths) < nframes and current < total_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(current))
        ok, frame = cap.read()
        if not ok:
            break
        dst = out_dir / f"frame_{idx:03d}.jpg"
        if not dst.exists():
            ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ok2:
                dst.write_bytes(buf.tobytes())
        paths.append(dst)
        current = (idx + 1) * (total_frames / nframes)
        idx += 1
    cap.release()
    return paths


def build_prompt(row: dict, data_root: Path, media_dir: Path, item_id: str) -> tuple[list, list]:
    """(system + user messages with `<image>` markers, image list) from a recorded row."""
    msgs = row.get("messages") or []
    if not msgs or msgs[0].get("role") != "system":
        raise ValueError("no system message")
    system_text = text_of(msgs[0]["content"])
    user_text = next((text_of(m.get("content")) for m in msgs if m.get("role") == "user"), "")
    if not user_text:
        raise ValueError("no user message")

    pieces, images = [], []
    for entry in [m for m in (row.get("omni_modal_input") or []) if m.get("path")]:
        if media_kind(entry) == "audio":
            continue
        src = data_root / entry["path"]
        if not src.exists():
            raise FileNotFoundError(str(src))
        if media_kind(entry) == "video":
            frames = extract_frames(src, media_dir / "frames" / item_id)
            if not frames:
                raise ValueError(f"no frames extracted from {src.name}")
            pieces.append(f"[The following {len(frames)} images are key frames extracted from video: {src.name}]")
            for f in frames:
                pieces.append("<image>")
                images.append({"image": str(f)})
        else:
            dst = media_dir / "media" / item_id / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copy2(src, dst)
            pieces.append("<image>")
            images.append({"image": str(dst)})
    pieces.append(user_text)
    return [{"role": "system", "content": system_text}, {"role": "user", "content": "".join(pieces)}], images


def student_tools_for(row: dict) -> list:
    """Tool schemas for an item: the base tools plus `read_*` for its media kinds."""
    flags = {"video": False, "audio": False, "image": False}
    for item in row.get("omni_modal_input") or []:
        path = item.get("path") if isinstance(item, dict) else item
        kind = item.get("type", "") if isinstance(item, dict) else ""
        if not path or path.startswith(("http://", "https://")):
            continue
        if not kind:
            if path.endswith((".mp4", ".mkv", ".avi", ".webm")):
                kind = "video"
            elif path.endswith((".wav", ".mp3", ".flac", ".m4a")):
                kind = "audio"
            else:
                kind = "image"
        if kind in flags:
            flags[kind] = True
    tools = list(rba.OPENAI_TOOLS_SCHEMA)
    if flags["video"]:
        tools.append(rba.get_openai_function_read_video())
    if flags["audio"]:
        tools.append(rba.get_openai_function_read_audio())
    if flags["image"]:
        tools.append(rba.get_openai_function_read_image())
    return tools


class NoteRewriter:
    """Adds the video duration to key-frame notes."""

    def __init__(self, data_root: Path):
        self.data_root = data_root
        self.durations: dict[str, float] = {}

    def duration(self, name: str) -> float:
        if name not in self.durations:
            path = next((p for p in (self.data_root / "videos" / name, self.data_root / name) if p.is_file()), None)
            if path is None:
                raise FileNotFoundError(f"{name} not under {self.data_root}/videos or {self.data_root}")
            value = rba.probe_video_duration(str(path))
            if value is None:
                raise ValueError(f"cannot read the duration of {name}")
            self.durations[name] = value
        return self.durations[name]

    def __call__(self, text: str) -> str:
        return OLD_NOTE.sub(lambda m: rba.keyframe_note(int(m.group("n")), m.group("name"),
                                                        self.duration(m.group("name"))), text)


def recorded_row(item: dict, data_root: str, agent: rba.QwenBaseAgent, asr: rba.ASRManager) -> dict:
    """The harness's first request for an item, in the shape of a recorded row."""
    question, media_items = rba.prepare_item(item, data_root, asr)
    messages, _, _ = agent.build_first_turn(question, media_items)
    return {"id": item["id"], "answer": item.get("answer", ""), "omni_modal_input": item.get("omni_modal_input"),
            "messages": messages}


def build_row(row: dict, data_root: Path, media_dir: Path) -> dict:
    item_id = str(row.get("id"))
    prompt, images = build_prompt(row, data_root, media_dir, item_id)
    return {
        "prompt": prompt,
        "images": images,
        TOOLS_COLUMN: json.dumps(student_tools_for(row), ensure_ascii=False),
        "agent_name": AGENT_NAME,
        "data_source": "omnigaia",
        "extra_info": {"item_id": item_id},
        "reward_model": {"style": "rule", "ground_truth": str(row.get("answer", ""))},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--items", help="JSON list of items (id, question, answer, omni_modal_input)")
    src.add_argument("--recording", help="harness incremental.jsonl whose first requests are reused as recorded")
    ap.add_argument("--data-root", required=True, help="root the items' relative media paths resolve against")
    ap.add_argument("--media-dir", required=True, help="where key frames and copied images are written")
    ap.add_argument("--asr-cache-dir", help="ASR transcript cache (--items only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    data_root, media_dir = Path(args.data_root), Path(args.media_dir)

    if args.recording:
        with open(args.recording, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    else:
        with open(args.items, encoding="utf-8") as fh:
            rows = json.load(fh)
    if args.limit:
        rows = rows[: args.limit]
    if len({str(r["id"]) for r in rows}) != len(rows):
        raise SystemExit("item ids are not unique; the training loop joins episodes to items by id")

    skipped = []
    if args.recording:
        kept = []
        for r in rows:
            roles = [m.get("role") for m in (r.get("messages") or [])[:3]]
            if roles == ["system", "user", "assistant"]:
                kept.append(r)
            else:
                skipped.append((str(r.get("id")), f"recorded roles {roles}"))
        rows = kept
    else:
        if not args.asr_cache_dir:
            ap.error("--items needs --asr-cache-dir")
        agent = rba.QwenBaseAgent(api_key="unused", model="unused", api_base_url="http://127.0.0.1:1/v1",
                                  enable_active_perception=True, data_root=args.data_root)
        asr = rba.ASRManager(args.asr_cache_dir)
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            rows = list(pool.map(lambda it: recorded_row(it, args.data_root, agent, asr), rows))
        failed = [str(r["id"]) for r in rows if "[ASR Error:" in text_of(r["messages"][1]["content"])]
        if failed:
            raise SystemExit(f"ASR failed for {len(failed)} items (first: {failed[:5]}); check DASHSCOPE_API_KEY "
                             "and rerun, cached transcripts are kept")

    def attempt(row):
        try:
            return build_row(row, data_root, media_dir)
        except Exception as e:
            return (str(row.get("id")), f"{type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(attempt, rows))
    built = [r for r in results if isinstance(r, dict)]
    skipped += [r for r in results if isinstance(r, tuple)]
    notes = NoteRewriter(data_root)
    for i, r in enumerate(built):
        r["prompt"] = [{**m, "content": notes(m["content"])} for m in r["prompt"]]
        r["extra_info"]["index"] = i

    import pandas as pd

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    pd.DataFrame(built).to_parquet(args.out)
    n_img = [len(r["images"]) for r in built]
    print(f"wrote {args.out}: {len(built)} rows, {sum(n_img)} images (max {max(n_img, default=0)} per row), "
          f"skipped {len(skipped)}")
    for item_id, why in skipped[:20]:
        print(f"  skipped id={item_id}: {why}")


if __name__ == "__main__":
    main()
