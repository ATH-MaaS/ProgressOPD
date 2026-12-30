"""The two top-K divergences of Δ-OPD, computed from one log-softmax per position."""
from __future__ import annotations

import torch

DEFAULT_CHUNK_SIZE = 256


def assert_strict_on_policy(*, ppo_epochs: int, ppo_mini_batch_size: int, train_batch_size: int) -> None:
    problems = []
    if ppo_epochs != 1:
        problems.append(f"ppo_epochs={ppo_epochs} (must be 1)")
    if ppo_mini_batch_size != train_batch_size:
        problems.append(f"ppo_mini_batch_size={ppo_mini_batch_size} != train_batch_size={train_batch_size}")
    if problems:
        raise ValueError("the objective assumes strict on-policy sampling (ratio == 1): " + "; ".join(problems))


def _weights(log_q_cand, valid):
    """q renormalised inside K (softmax of log q over the candidate axis)."""
    w = torch.softmax(log_q_cand.masked_fill(~valid, float("-inf")), dim=-1)
    return torch.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)


def _pg_terms(ratio, adv, clip_low, clip_high, clip_c):
    """PPO dual-clip surrogate and its d(loss)/d(ratio), branch treated as constant."""
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1 - clip_low, 1 + clip_high)
    c1 = torch.maximum(pg1, pg2)
    pg3 = -adv * clip_c
    c2 = torch.minimum(pg3, c1)
    out = torch.where(adv < 0, c2, c1)

    inside_clip = (ratio > 1 - clip_low) & (ratio < 1 + clip_high)
    d_pg2 = torch.where(inside_clip, -adv, torch.zeros_like(adv))
    d_c1 = torch.where(pg2 > pg1, d_pg2, -adv)
    d_c2 = torch.where(pg3 < c1, torch.zeros_like(adv), d_c1)
    d_out = torch.where(adv < 0, d_c2, d_c1)
    return out, d_out


class _RoutedTopK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, student_logits, is_fwd, cand_ids, teacher_logp, student_old_logp, valid,
                clip_low, clip_high, clip_c, fwd_ids, fwd_logp, fwd_valid, chunk_size):
        n_pos = student_logits.shape[0]
        f32 = {"dtype": torch.float32, "device": student_logits.device}
        losses_rev = torch.empty(n_pos, **f32)
        losses_fwd = torch.empty(n_pos, **f32) if is_fwd is not None else None
        grad = torch.empty_like(student_logits)

        for start in range(0, n_pos, chunk_size):
            end = min(start + chunk_size, n_pos)
            log_q_all = torch.log_softmax(student_logits[start:end].float(), dim=-1)
            q_all = log_q_all.exp()

            ids = cand_ids[start:end]
            t_logp = teacher_logp[start:end].float()
            old = student_old_logp[start:end].float()
            ok = valid[start:end]
            log_q_cand = log_q_all.gather(-1, ids)
            kl_old = torch.where(ok, old - t_logp, torch.zeros_like(old))
            adv = -kl_old * _weights(old, ok)
            nak = log_q_cand - old
            nak_in_range = (nak > -20.0) & (nak < 20.0)
            ratio = torch.exp(torch.clamp(nak, min=-20.0, max=20.0))
            out, d_out = _pg_terms(ratio, adv, clip_low, clip_high, clip_c)
            out = torch.where(ok, out, torch.zeros_like(out))
            coef = torch.where(ok & nak_in_range, d_out * ratio, torch.zeros_like(out))
            losses_rev[start:end] = out.sum(dim=-1)
            grad_rev = -q_all * coef.sum(dim=-1, keepdim=True)
            grad_rev.scatter_add_(-1, ids, coef)

            # The baseline shares the reverse branch with Δ-OPD at every position.
            if is_fwd is None:
                grad[start:end] = grad_rev.to(grad.dtype)
                continue

            ids_f = fwd_ids[start:end]
            t_logp_f = fwd_logp[start:end].float()
            ok_f = fwd_valid[start:end]
            log_q_cand_f = log_q_all.gather(-1, ids_f)
            p_cand = torch.where(ok_f, t_logp_f.exp(), torch.zeros_like(t_logp_f))
            losses_fwd[start:end] = (p_cand * (t_logp_f - log_q_cand_f)).sum(dim=-1)
            grad_fwd = q_all * p_cand.sum(dim=-1, keepdim=True)
            grad_fwd.scatter_add_(-1, ids_f, -p_cand)

            sel = is_fwd[start:end].unsqueeze(-1)
            grad[start:end] = torch.where(sel, grad_fwd, grad_rev).to(grad.dtype)

        ctx.save_for_backward(grad, is_fwd)
        return losses_rev, losses_fwd

    @staticmethod
    def backward(ctx, g_rev, g_fwd):
        grad, is_fwd = ctx.saved_tensors
        if is_fwd is None:
            return (grad * g_rev.unsqueeze(-1).to(grad.dtype),) + (None,) * 12
        stray = torch.where(is_fwd, g_rev != 0, g_fwd != 0)
        if bool(stray.any()):
            raise RuntimeError(
                f"routed top-K kernel: {int(stray.sum())} positions received gradient on the branch "
                "they were not routed to"
            )
        g = torch.where(is_fwd, g_fwd, g_rev)
        return (grad * g.unsqueeze(-1).to(grad.dtype),) + (None,) * 12


def _check(student_logits, cand_ids, teacher_logp, valid_mask):
    if student_logits.dim() != 2:
        raise ValueError(f"expected student_logits (n_positions, vocab), got {tuple(student_logits.shape)}")
    if cand_ids.shape != teacher_logp.shape or cand_ids.shape[0] != student_logits.shape[0]:
        raise ValueError(f"shape mismatch: logits {tuple(student_logits.shape)}, ids {tuple(cand_ids.shape)}, "
                         f"log p {tuple(teacher_logp.shape)}")
    if valid_mask is None:
        return torch.ones_like(cand_ids, dtype=torch.bool)
    if valid_mask.shape != cand_ids.shape:
        raise ValueError(f"valid_mask must match cand_ids, got {tuple(valid_mask.shape)}")
    return valid_mask


def reverse_topk_loss(
    student_logits: torch.Tensor,
    cand_ids: torch.Tensor,
    teacher_logp: torch.Tensor,
    student_old_logp: torch.Tensor,
    *,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    clip_ratio_c: float = 3.0,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """Standard OPD on student top-K candidates, with no turn routing or teacher top-K."""
    valid = _check(student_logits, cand_ids, teacher_logp, None)
    if student_old_logp.shape != cand_ids.shape:
        raise ValueError("student_old_logp must match cand_ids")
    loss, _ = _RoutedTopK.apply(
        student_logits, None, cand_ids.long(), teacher_logp.detach(), student_old_logp.detach(), valid,
        clip_ratio_low, clip_ratio_high, clip_ratio_c, None, None, None, chunk_size,
    )
    return loss


def routed_topk_loss(
    student_logits: torch.Tensor,
    is_fwd: torch.Tensor,
    cand_ids: torch.Tensor,
    teacher_logp: torch.Tensor,
    student_old_logp: torch.Tensor,
    fwd_ids: torch.Tensor,
    fwd_logp: torch.Tensor,
    *,
    clip_ratio_low: float = 0.2,
    clip_ratio_high: float = 0.2,
    clip_ratio_c: float = 3.0,
    valid_mask: torch.Tensor | None = None,
    fwd_valid_mask: torch.Tensor | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-position reverse- and forward-KL losses, routed by `is_fwd`."""
    valid_mask = _check(student_logits, cand_ids, teacher_logp, valid_mask)
    fwd_valid_mask = _check(student_logits, fwd_ids, fwd_logp, fwd_valid_mask)
    if student_old_logp.shape != cand_ids.shape:
        raise ValueError(f"student_old_logp must match cand_ids, got {tuple(student_old_logp.shape)}")
    n_pos = student_logits.shape[0]
    if is_fwd.shape != (n_pos,) or is_fwd.dtype != torch.bool:
        raise ValueError(f"is_fwd must be a bool tensor of shape ({n_pos},), got {tuple(is_fwd.shape)} {is_fwd.dtype}")
    return _RoutedTopK.apply(
        student_logits, is_fwd, cand_ids.long(), teacher_logp.detach(), student_old_logp.detach(), valid_mask,
        clip_ratio_low, clip_ratio_high, clip_ratio_c,
        fwd_ids.long(), fwd_logp.detach(), fwd_valid_mask, chunk_size,
    )
