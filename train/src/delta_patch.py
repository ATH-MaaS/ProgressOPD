"""Register Δ-OPD and the standard OPD baseline in verl."""
from __future__ import annotations

from typing import Any

import torch
from tensordict import TensorDict

from verl.trainer.distillation.losses import DistillationLossSettings, register_distillation_loss
from verl.utils import tensordict_utils as tu
from verl.workers.config import ActorConfig, DistillationConfig
from verl.workers.utils.padding import no_padding_2_padding

import delta_opd as D
from delta_loss import reverse_topk_loss, routed_topk_loss

LOSS_MODE = "delta_opd"
BASELINE_MODE = "reverse_kl_topk"

KEY_S_IDS = "student_top_k_ids"
KEY_S_LOGP = "student_top_k_log_probs"
KEY_T_ON_S = "teacher_on_student_log_probs"
KEY_T_IDS = "teacher_top_k_ids"
KEY_T_LOGP = "teacher_top_k_log_probs"
EMIT_FLAG = "opd_emit_student_topk"

CLIP_RATIO_C = 3.0


def _as_sp_local(tensor: torch.Tensor, expected_pos: int) -> torch.Tensor:
    """A per-token batch tensor in the (1, n_local, K) frame of this rank's logits."""
    from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor

    if tensor.is_nested:
        tensor = tensor.values()
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if get_ulysses_sequence_parallel_world_size() > 1:
        tensor = slice_input_tensor(tensor, dim=1)
    assert tensor.shape[1] == expected_pos, f"position count mismatch after SP slice: {tensor.shape[1]} vs {expected_pos}"
    return tensor


def emit_student_topk(student_logits: torch.Tensor, config: DistillationConfig) -> dict[str, torch.Tensor]:
    """The student's own top-K ids and log-probabilities, from the no-grad pass."""
    k = config.distillation_loss.topk
    logits = student_logits[0]
    ids = torch.topk(logits, k=k, dim=-1).indices
    log_q = torch.log_softmax(logits.float(), dim=-1).gather(-1, ids)
    return {KEY_S_IDS: ids.unsqueeze(0).to(torch.int64), KEY_S_LOGP: log_q.unsqueeze(0)}


def _to_list(raw):
    if isinstance(raw, torch.Tensor):
        return raw.detach().reshape(-1).tolist()
    if hasattr(raw, "tolist"):
        try:
            return list(raw.tolist())
        except Exception:
            return list(raw)
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return [raw]


def _sample_list(data, key, bsz):
    """Per-row values of an extra_fields key."""
    raw = tu.get_non_tensor_data(data=data, key=key, default=None)
    if raw is None:
        rows = tu.get_non_tensor_data(data=data, key="extra_fields", default=None)
        if rows is None:
            return [None] * bsz
        raw = [(r.get(key) if isinstance(r, dict) else None) for r in _to_list(rows)]
    out = _to_list(raw)[:bsz]
    return out + [None] * (bsz - len(out))


def _row_lengths(data):
    """(prompt_lens, resp_lens) per row, from the fields `no_padding_2_padding` reads."""
    prompts, responses = data["prompts"], data["responses"]
    if getattr(prompts, "is_nested", False):
        prompt_lens, resp_lens = prompts.offsets().diff(), responses.offsets().diff()
    else:
        attention_mask = data["attention_mask"]
        p_len = prompts.shape[1]
        prompt_lens = attention_mask[:, :p_len].sum(dim=1)
        resp_lens = attention_mask[:, p_len:].sum(dim=1)
    return prompt_lens.to(torch.long), resp_lens.to(torch.long)


def plan_rows(data, bsz):
    """Per row `(turns, plans, n_resp)` from the turn table, the probe's V_t and the certificate."""
    tables = _sample_list(data, D.TURNS_KEY, bsz)
    eqs = _sample_list(data, D.LLM_EQ_KEY, bsz)
    if D.V_KEY not in data.keys() or D.V_OK_KEY not in data.keys():
        raise KeyError(f"the batch carries no {D.V_KEY}/{D.V_OK_KEY}: the turn-value probe did not run")
    v_all = data[D.V_KEY].detach().float().cpu()
    ok_all = data[D.V_OK_KEY].detach().float().cpu()
    _prompt_lens, resp_lens = _row_lengths(data)
    rows = []
    for i in range(bsz):
        parsed = D.turns_from_json(tables[i])
        if parsed is None:
            raise RuntimeError(f"row {i} has no {D.TURNS_KEY}; the batch must come from the online agent loop")
        turns, n_resp, n_gen = parsed
        D.check_turn_table(turns, n_resp, n_gen)
        if n_resp != int(resp_lens[i]):
            raise RuntimeError(f"row {i}: turn table covers {n_resp} response tokens, the batch row has {int(resp_lens[i])}")
        v = D.v_list_from_row(v_all[i].tolist(), ok_all[i].tolist(), len(turns))
        try:
            eq = None if eqs[i] is None else int(eqs[i])
        except (TypeError, ValueError):
            eq = None
        rows.append((turns, D.plan_episode(turns, v, eq), n_resp))
    return rows


def positions(rows, data, n_pos):
    """Per packed position on this rank's SP slice: (route, u, tabled)."""
    prompt_lens, resp_lens = _row_lengths(data)
    seq_lens = (prompt_lens + resp_lens).tolist()
    total = int(sum(seq_lens))
    route = torch.full((total,), D.ROUTE_REV, dtype=torch.long)
    weight = torch.zeros(total, dtype=torch.float32)
    tabled = torch.zeros(total, dtype=torch.bool)
    lens = [x for turns, plans, _n in rows for x in D.supervised_turn_lengths(turns, plans)]
    mean_len = D.mean_unit_len(lens)
    start = 0
    for (turns, plans, n_resp), p_len, s_len in zip(rows, prompt_lens.tolist(), seq_lens, strict=True):
        r, u, t = D.row_weights(turns, plans, n_resp, mean_len)
        base = start + int(p_len) - 1
        if n_resp:
            route[base: base + n_resp] = torch.tensor(r, dtype=torch.long)
            weight[base: base + n_resp] = torch.tensor(u, dtype=torch.float32)
            tabled[base: base + n_resp] = torch.tensor(t, dtype=torch.bool)
        start += s_len
    dev = prompt_lens.device
    sp = lambda x: _as_sp_local(x.to(dev).unsqueeze(-1), n_pos)[0, :, 0]
    return sp(route), sp(weight), sp(tabled)


def compute_delta_opd_logits(student_logits: torch.Tensor, data: TensorDict, config: DistillationConfig) -> dict[str, torch.Tensor]:
    assert config.distillation_loss.loss_max_clamp is None, (
        "launch with distillation.distillation_loss.loss_max_clamp=null; the forward branch exceeds verl's ±10 clamp"
    )
    n_pos = student_logits.shape[1]
    missing = [k for k in (KEY_S_IDS, KEY_S_LOGP, KEY_T_ON_S, KEY_T_IDS, KEY_T_LOGP) if k not in data.keys()]
    if missing:
        raise KeyError(f"delta_opd needs {missing} in the batch (student no-grad pass + in-process teacher)")
    cand_ids = _as_sp_local(data[KEY_S_IDS], n_pos)[0].long()
    student_old_logp = _as_sp_local(data[KEY_S_LOGP], n_pos)[0]
    teacher_logp = _as_sp_local(data[KEY_T_ON_S], n_pos)[0]
    pool_ids = _as_sp_local(data[KEY_T_IDS], n_pos)[0].long()
    pool_logp = _as_sp_local(data[KEY_T_LOGP], n_pos)[0]

    prompt_lens, _ = _row_lengths(data)
    rows = plan_rows(data, int(prompt_lens.numel()))
    route, weight, tabled = positions(rows, data, n_pos)
    is_fwd = (route == D.ROUTE_FWD).to(student_logits.device)
    loss_cfg = config.distillation_loss
    losses_rev, losses_fwd = routed_topk_loss(
        student_logits[0], is_fwd, cand_ids, teacher_logp, student_old_logp, pool_ids, pool_logp,
        clip_ratio_low=loss_cfg.clip_ratio_low, clip_ratio_high=loss_cfg.clip_ratio_high, clip_ratio_c=CLIP_RATIO_C,
    )
    dev = student_logits.device
    return {
        "distillation_losses": losses_rev.unsqueeze(0),
        "dopd_fwd_losses": losses_fwd.unsqueeze(0),
        "dopd_route": route.to(dev).float().unsqueeze(0),
        "dopd_weight": weight.to(dev).float().unsqueeze(0),
        "dopd_tabled": (tabled.to(dev).float() + 1.0).unsqueeze(0),
    }


def _decline_on_emit_pass(data: TensorDict) -> tuple[torch.Tensor, dict[str, Any]]:
    """Zero loss matrix for the no-grad pass."""
    if not tu.get_non_tensor_data(data=data, key=EMIT_FLAG, default=False):
        raise KeyError("model_output carries no distillation_losses and the batch is not an emit pass")
    assert not torch.is_grad_enabled(), "the emit flag reached a pass with gradients enabled"
    mask = data["response_mask"]
    mask = mask.bool().to_padded_tensor(False) if mask.is_nested else mask.bool()
    return torch.zeros(mask.shape, dtype=torch.float32, device=mask.device), {}


@register_distillation_loss(DistillationLossSettings(names=[LOSS_MODE], use_topk=True))
def delta_opd_loss(config: ActorConfig, distillation_config: DistillationConfig, model_output: dict,
                   data: TensorDict) -> tuple[torch.Tensor, dict[str, Any]]:
    if "distillation_losses" not in model_output:
        return _decline_on_emit_pass(data)
    rev = no_padding_2_padding(model_output["distillation_losses"], data)
    fwd = no_padding_2_padding(model_output["dopd_fwd_losses"], data)
    route = no_padding_2_padding(model_output["dopd_route"], data).round().long()
    weight = no_padding_2_padding(model_output["dopd_weight"], data)
    tabled = no_padding_2_padding(model_output["dopd_tabled"], data).round().long() == 2
    mask = data["response_mask"]
    mask = mask.bool().to_padded_tensor(False) if mask.is_nested else mask.bool()
    assert rev.shape == fwd.shape == route.shape == weight.shape == tabled.shape == mask.shape

    n_bad = int((tabled != mask).sum().item())
    if n_bad:
        raise RuntimeError(f"turn table and response_mask disagree on {n_bad} positions; refusing to train")
    rows = plan_rows(data, mask.shape[0])
    sup = (weight > 0) & mask
    for i, (turns, plans, _n) in enumerate(rows):
        want = sum(D.supervised_turn_lengths(turns, plans))
        got = int(sup[i].sum().item())
        if got != want:
            raise RuntimeError(f"row {i}: {got} supervised positions, the plan supervises {want} tokens")

    losses = torch.where(route == D.ROUTE_FWD, fwd, rev) * weight
    return losses, {}


def compute_opd_logits(student_logits, data, config):
    """The baseline scores only the student's candidates, including the final turn."""
    loss_cfg = config.distillation_loss
    if loss_cfg.loss_max_clamp is not None:
        raise ValueError("OPD requires distillation.distillation_loss.loss_max_clamp=null")
    n_pos = student_logits.shape[1]
    ids, target, old = (
        _as_sp_local(data[key], n_pos)[0] for key in (KEY_S_IDS, KEY_T_ON_S, KEY_S_LOGP)
    )
    loss = reverse_topk_loss(
        student_logits[0], ids, target, old,
        clip_ratio_low=loss_cfg.clip_ratio_low, clip_ratio_high=loss_cfg.clip_ratio_high,
        clip_ratio_c=CLIP_RATIO_C,
    )
    return {"distillation_losses": loss.unsqueeze(0)}


@register_distillation_loss(DistillationLossSettings(names=[BASELINE_MODE], use_topk=True))
def standard_opd_loss(config, distillation_config, model_output, data):
    """verl applies its token mean over assistant positions in the response mask."""
    if "distillation_losses" not in model_output:
        return _decline_on_emit_pass(data)
    return no_padding_2_padding(model_output["distillation_losses"], data), {}


def _install():
    """Share student candidate collection between both on-policy objectives."""
    import verl.trainer.distillation.losses as vlosses

    if getattr(vlosses, "_delta_opd_installed", False):
        return
    original = vlosses.compute_topk_loss

    def compute_topk_loss(config, distillation_config, data, student_logits, data_format):
        mode = distillation_config.distillation_loss.loss_mode
        if mode not in (LOSS_MODE, BASELINE_MODE):
            return original(config, distillation_config, data, student_logits, data_format)
        if config.loss_agg_mode != "token-mean":
            raise ValueError(f"{mode} requires actor.loss_agg_mode=token-mean")
        if tu.get_non_tensor_data(data=data, key=EMIT_FLAG, default=False):
            emit = emit_student_topk(student_logits, distillation_config)
            for k, v in emit.items():
                assert v.shape[:2] == student_logits.shape[:2] and v.dim() == 3, f"emit {k}: {v.shape}"
            return emit
        compute = compute_delta_opd_logits if mode == LOSS_MODE else compute_opd_logits
        outputs = compute(student_logits, data, distillation_config)
        for k, v in outputs.items():
            assert v.shape == student_logits.shape[:2], f"expected {student_logits.shape[:2]}, got {v.shape} for {k=}"
        return outputs

    vlosses.compute_topk_loss = compute_topk_loss
    vlosses._delta_opd_installed = True


_install()
