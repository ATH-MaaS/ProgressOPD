"""V_t at every turn boundary of an online episode, scored on the actor."""
from __future__ import annotations

import math
from datetime import timedelta

import torch

import delta_opd as D
from qwen35 import ANSWER_OPEN

SYMMETRY_TIMEOUT_S = 300


def _to_list(raw):
    if isinstance(raw, torch.Tensor):
        return raw.detach().reshape(-1).tolist()
    if hasattr(raw, "data") and not isinstance(raw, (list, tuple, dict)):
        try:
            raw = raw.data
        except Exception:
            pass
    if hasattr(raw, "tolist"):
        try:
            return list(raw.tolist())
        except Exception:
            return list(raw)
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _row_field(data, key: str, bsz: int) -> list:
    """Per-row value of an extra_fields key: flattened column first, dict column second."""
    from verl.utils import tensordict_utils as tu

    raw = tu.get_non_tensor_data(data, key, None) if key in data.keys() else None
    if raw is None:
        rows = tu.get_non_tensor_data(data, "extra_fields", None) if "extra_fields" in data.keys() else None
        if rows is None:
            return [None] * bsz
        raw = [(r.get(key) if isinstance(r, dict) else None) for r in _to_list(rows)]
    out = _to_list(raw)[:bsz]
    return out + [None] * (bsz - len(out))


def _row_ids(data, bsz: int) -> tuple[list[list[int]], list[list[int]]]:
    """(prompt_ids, response_ids) per row as Python lists, nested or padded layout."""
    prompts, responses = data["prompts"], data["responses"]
    if getattr(prompts, "is_nested", False):
        p_rows = [t.tolist() for t in prompts.unbind()]
        r_rows = [t.tolist() for t in responses.unbind()]
    else:
        attention_mask = data["attention_mask"]
        p_len = prompts.shape[1]
        p_rows, r_rows = [], []
        for i in range(bsz):
            p_rows.append(prompts[i][attention_mask[i, :p_len].bool()].tolist())
            r_rows.append(responses[i][attention_mask[i, p_len:].bool()].tolist())
    if len(p_rows) != bsz or len(r_rows) != bsz:
        raise RuntimeError(f"turn-value probe: {len(p_rows)}/{len(r_rows)} rows of ids for bsz {bsz}")
    return p_rows, r_rows


def _encode(tokenizer, text) -> list:
    out = tokenizer(text or "", add_special_tokens=False)
    ids = out["input_ids"] if isinstance(out, dict) else out.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def gold_suffix(tokenizer, gold: str) -> tuple[list[int], int]:
    """(ids of "<answer>" + gold, n_gold); n_gold <= 0 means unscorable."""
    head = _encode(tokenizer, ANSWER_OPEN)
    full = _encode(tokenizer, ANSWER_OPEN + (gold or ""))
    return full, len(full) - len(head)


def mean_gold_logprob(log_probs_row: torch.Tensor, n_gold: int) -> float | None:
    """Mean log-probability of the gold tokens at the end of a context."""
    if n_gold <= 0:
        return None
    row = log_probs_row.detach().float().reshape(-1)
    start = int(row.numel()) - n_gold - 1
    if start < 0:
        return None
    tail = row[start: row.numel() - 1]
    return float(tail.mean().item()) if tail.numel() else None


def _grid_rows(grid):
    if grid is None:
        return None
    g = grid if torch.is_tensor(grid) else torch.as_tensor(grid)
    return g.reshape(0, 3) if g.numel() == 0 else g.reshape(-1, g.shape[-1])


def _vision_token_counts(ids, image_token_id, video_token_id):
    n_img = int((ids == image_token_id).sum().item()) if image_token_id is not None else 0
    n_vid = int((ids == video_token_id).sum().item()) if video_token_id is not None else 0
    return n_img, n_vid


def _expected_feature_counts(mm, merge_size):
    """Number of image/video features the pixels in `mm` produce."""
    if not mm:
        return 0, 0
    div = max(int(merge_size or 1), 1) ** 2

    def total(grid):
        g = _grid_rows(grid)
        if g is None or g.shape[0] == 0:
            return 0
        return int((g[:, 0] * g[:, 1] * g[:, 2]).sum().item()) // div

    return total(mm.get("image_grid_thw")), total(mm.get("video_grid_thw"))


def _prefix_count(grid, n_tokens: int, div: int):
    """How many leading grid rows account for exactly `n_tokens` placeholders, or None."""
    if n_tokens == 0:
        return 0
    if grid is None or grid.shape[0] == 0:
        return None
    cum = torch.cumsum((grid[:, 0] * grid[:, 1] * grid[:, 2]) // div, 0)
    hit = (cum == n_tokens).nonzero()
    return None if hit.numel() == 0 else int(hit[0].item()) + 1


def slice_media_prefix(mm: dict, n_img_tok: int, n_vid_tok: int, merge_size: int):
    """The prefix of a row's media seen by one context."""
    if not mm:
        return {} if (n_img_tok == 0 and n_vid_tok == 0) else None
    div = max(int(merge_size or 1), 1) ** 2
    img_grid, vid_grid = _grid_rows(mm.get("image_grid_thw")), _grid_rows(mm.get("video_grid_thw"))
    k_img, k_vid = _prefix_count(img_grid, n_img_tok, div), _prefix_count(vid_grid, n_vid_tok, div)
    if k_img is None or k_vid is None:
        return None
    if k_img == 0 and k_vid == 0:
        return {}
    n_img = int(img_grid.shape[0]) if img_grid is not None else 0
    n_vid = int(vid_grid.shape[0]) if vid_grid is not None else 0
    out = {}
    if k_img > 0:
        g = img_grid[:k_img]
        n_patch = int((g[:, 0] * g[:, 1] * g[:, 2]).sum().item())
        pv = mm.get("pixel_values")
        if pv is None or pv.shape[0] < n_patch:
            return None
        out["image_grid_thw"] = g
        out["pixel_values"] = pv[:n_patch]
        out["images_seqlens"] = torch.repeat_interleave(g[:, 1] * g[:, 2], g[:, 0])
    if k_vid > 0:
        g = vid_grid[:k_vid]
        n_patch = int((g[:, 0] * g[:, 1] * g[:, 2]).sum().item())
        pv = mm.get("pixel_values_videos")
        if pv is None or pv.shape[0] < n_patch:
            return None
        out["video_grid_thw"] = g
        out["pixel_values_videos"] = pv[:n_patch]
    per_video_keys = ("second_per_grid_ts", "video_metadata", "video_second_per_grid")
    for key, val in mm.items():
        if key in out or key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw", "images_seqlens"):
            continue
        length = val.shape[0] if torch.is_tensor(val) and val.dim() > 0 else (len(val) if isinstance(val, (list, tuple)) else None)
        is_vid = length is not None and length == n_vid and (length != n_img or "video" in key or key in per_video_keys)
        is_img = length is not None and length == n_img and (length != n_vid or "image" in key)
        if is_vid and not (is_img and "image" in key):
            out[key] = val[:k_vid]
        elif is_img:
            out[key] = val[:k_img]
        else:
            out[key] = val
    return out


def _mrope_position_ids(processor, seq, mm, n_channels):
    """Position ids for one context: text arange and vision mrope."""
    from verl.models.transformers.qwen3_vl import get_rope_index

    attn = torch.ones_like(seq)
    vision = get_rope_index(
        processor, input_ids=seq,
        image_grid_thw=mm.get("image_grid_thw") if mm else None,
        video_grid_thw=mm.get("video_grid_thw") if mm else None,
        attention_mask=attn,
    )
    if isinstance(vision, (tuple, list)):
        vision = vision[0]
    vision = vision.to(device=seq.device)
    if vision.dim() == 3:
        vision = vision.squeeze(1)
    text = torch.arange(seq.numel(), dtype=vision.dtype, device=seq.device)
    out = torch.cat((text.unsqueeze(0), vision), dim=0)
    return out if out.shape[0] == n_channels else None


def _processor_of(engine):
    proc = getattr(getattr(engine, "model_config", None), "processor", None)
    return proc if (proc is not None and hasattr(proc, "image_processor")) else None


def build_gold_batch(student_data, seqs, n_golds, row_index, n_channels: int, processor, bad_ctx: list):
    """A TensorDict with one row per context, carrying what the engine reads."""
    from tensordict import NonTensorData, TensorDict
    from verl.utils import tensordict_utils as tu
    from verl.utils.tensordict_utils import nested_tensor_from_tensor_list

    ids0 = student_data["input_ids"]
    device = ids0.values().device if getattr(ids0, "is_nested", False) else ids0.device
    n = len(seqs)
    seq_t = [torch.as_tensor(s, dtype=torch.long, device=device) for s in seqs]

    mm_list = None
    if processor is not None:
        try:
            mm_list = list(tu.get_non_tensor_data(student_data, "multi_modal_inputs", None) or [])
        except Exception:
            mm_list = None
        if not mm_list:
            try:
                mm_list = list(student_data["multi_modal_inputs"])
            except Exception:
                mm_list = None
    img_id = getattr(processor, "image_token_id", None) if processor else None
    vid_id = getattr(processor, "video_token_id", None) if processor else None
    merge_size = getattr(getattr(processor, "image_processor", None), "merge_size", 1) if processor else 1

    row_media, row_pos = [], []
    for k, seq in enumerate(seq_t):
        r = int(row_index[k])
        candidate = (mm_list[r] or {}) if (mm_list and r < len(mm_list)) else {}
        got = _vision_token_counts(seq, img_id, vid_id)
        if not any(got):
            row_media.append({})
            row_pos.append(None)
            continue
        sliced = slice_media_prefix(candidate, got[0], got[1], merge_size) if mm_list is not None else None
        mrope = None
        if sliced:
            assert _expected_feature_counts(sliced, merge_size) == got, "slice_media_prefix invariant"
            mrope = _mrope_position_ids(processor, seq, sliced, n_channels)
        if sliced and mrope is not None:
            row_media.append(sliced)
            row_pos.append(mrope)
            continue
        bad_ctx.append(k)
        seq_t[k] = torch.zeros(2, dtype=torch.long, device=device)
        n_golds[k] = 1
        row_media.append({})
        row_pos.append(None)

    prompts, responses, pos, attn, loss = [], [], [], [], []
    for k, (seq, n_gold) in enumerate(zip(seq_t, n_golds, strict=True)):
        n_gold = int(n_gold)
        prompts.append(seq[:-n_gold] if n_gold > 0 else seq)
        responses.append(seq[-n_gold:] if n_gold > 0 else seq[:0])
        attn.append(torch.ones(seq.numel(), dtype=torch.int64, device=device))
        loss.append(torch.ones(max(n_gold, 0), dtype=torch.int64, device=device))
        if row_pos[k] is not None:
            pos.append(row_pos[k])
        else:
            ar = torch.arange(seq.numel(), dtype=torch.int64, device=device)
            pos.append(ar if n_channels == 1 else ar.unsqueeze(0).expand(n_channels, -1))

    gold = TensorDict({}, batch_size=[n])
    skip = {"use_dynamic_bsz", "max_token_len_per_gpu", "micro_batch_size_per_gpu", "multi_modal_inputs",
            "images_seqlens", "global_token_num"}
    for key, val in student_data.items():
        if key not in skip and isinstance(val, NonTensorData):
            tu.assign_non_tensor(gold, **{key: val.data})
    temp = student_data.get("temperature", None)
    if isinstance(temp, torch.Tensor) and not temp.is_nested and temp.dim() == 1 and temp.numel() == int(student_data.shape[0]):
        gold["temperature"] = temp[torch.as_tensor(row_index, device=temp.device)]
    gold["input_ids"] = torch.nested.as_nested_tensor(seq_t, layout=torch.jagged)
    gold["prompts"] = torch.nested.as_nested_tensor(prompts, layout=torch.jagged)
    gold["responses"] = torch.nested.as_nested_tensor(responses, layout=torch.jagged)
    gold["position_ids"] = (nested_tensor_from_tensor_list(pos, ragged_idx=2) if n_channels > 1
                            else torch.nested.as_nested_tensor(pos, layout=torch.jagged))
    gold["attention_mask"] = torch.nested.as_nested_tensor(attn, layout=torch.jagged)
    gold["response_mask"] = torch.nested.as_nested_tensor(loss, layout=torch.jagged)
    gold["loss_mask"] = gold["response_mask"]
    if any(m for m in row_media):
        tu.assign_non_tensor(gold, multi_modal_inputs=row_media)
    tu.assign_non_tensor(gold, compute_loss=False, distillation_use_topk=False, distillation_only=False,
                         calculate_entropy=False)
    return gold


def assert_forward_count_agrees(n_calls: int) -> None:
    """Number of probe forwards, equal on every rank."""
    if not torch.distributed.is_initialized():
        return
    try:
        if "gloo" not in str(torch.distributed.get_backend()).lower():
            return
    except Exception:
        return
    world = torch.distributed.get_world_size()
    counts = torch.zeros(world, dtype=torch.int64)
    counts[torch.distributed.get_rank()] = int(n_calls)
    try:
        work = torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM, async_op=True)
        work.wait(timedelta(seconds=SYMMETRY_TIMEOUT_S))
    except Exception as exc:
        print(f"[turn-value probe] rank-symmetry check did not complete ({type(exc).__name__}: {exc})", flush=True)
        return
    if int(counts.min()) != int(counts.max()):
        raise RuntimeError(f"turn-value probe is not rank-symmetric: forwards per rank = {counts.tolist()}")


def _dense(t: torch.Tensor) -> torch.Tensor:
    return t.detach().cpu().clone(memory_format=torch.contiguous_format)


def _pack(v, ok, n_turns) -> dict[str, torch.Tensor]:
    return {D.V_KEY: _dense(v), D.V_OK_KEY: _dense(ok), D.N_TURNS_KEY: _dense(n_turns)}


def score_turn_values(student, student_data, tokenizer) -> dict[str, torch.Tensor]:
    bsz = int(student_data.shape[0])
    n_layers = D.max_turns() + 1
    pos = student_data["position_ids"]
    n_channels = 1 if pos[0].dim() == 1 else int(pos[0].shape[0])

    tables = _row_field(student_data, D.TURNS_KEY, bsz)
    golds = _row_field(student_data, D.GOLD_KEY, bsz)
    p_rows, r_rows = _row_ids(student_data, bsz)

    afters: list[list[int | None]] = []
    suffixes: list[tuple[list[int], int]] = []
    n_turns = torch.zeros(bsz, dtype=torch.float32)
    for i in range(bsz):
        parsed = None
        try:
            parsed = D.turns_from_json(tables[i])
            if parsed is not None:
                turns, n_resp, n_gen = parsed
                D.check_turn_table(turns, n_resp, n_gen)
                if n_resp != len(r_rows[i]):
                    raise ValueError(f"table says {n_resp} response tokens, batch row has {len(r_rows[i])}")
        except Exception as error:
            print(f"[turn-value probe] row {i}: bad turn table ({type(error).__name__}: {error}); unscored", flush=True)
            parsed = None
        if parsed is None:
            afters.append([])
            suffixes.append(([], 0))
            continue
        turns, _n_resp, _n_gen = parsed
        n_turns[i] = float(len(turns))
        gold = golds[i] if isinstance(golds[i], str) else ("" if golds[i] is None else str(golds[i]))
        suf, n_g = gold_suffix(tokenizer, gold) if gold.strip() else ([], 0)
        if n_g <= 0:
            afters.append([])
            suffixes.append(([], 0))
            continue
        afters.append([t.after for t in turns])
        suffixes.append((suf, n_g))

    v = torch.full((bsz, n_layers), float("nan"), dtype=torch.float32)
    ok = torch.zeros((bsz, n_layers), dtype=torch.float32)
    assert_forward_count_agrees(1 if student is not None else 0)
    if student is None:
        return _pack(v, ok, n_turns)

    seqs, n_golds, row_index, where = [], [], [], []
    for i in range(bsz):
        suf, n_g = suffixes[i]
        if n_g <= 0:
            continue
        ctxs = [(0, p_rows[i])] + [(j + 1, p_rows[i] + r_rows[i][: int(a)])
                                   for j, a in enumerate(afters[i]) if a is not None]
        for j, ctx in ctxs:
            if j >= n_layers:
                continue
            seqs.append(list(ctx) + list(suf))
            n_golds.append(n_g)
            row_index.append(i)
            where.append((i, j))
    if not seqs:
        seqs, n_golds, row_index = [[0, 0]], [1], [0]
    bad_ctx: list[int] = []
    batch = build_gold_batch(student_data, seqs, list(n_golds), row_index, n_channels,
                             processor=_processor_of(student), bad_ctx=bad_ctx)
    out = student.infer_batch(data=batch)
    if out is not None:
        lp = out["log_probs"]
        rows = lp.unbind() if lp.is_nested else [lp[k] for k in range(len(seqs))]
        bad = set(bad_ctx)
        for k, (i, j) in enumerate(where):
            if k in bad:
                continue
            val = mean_gold_logprob(rows[k], n_golds[k])
            if val is None or math.isnan(val):
                continue
            v[i, j] = val
            ok[i, j] = 1.0
    return _pack(v, ok, n_turns)
