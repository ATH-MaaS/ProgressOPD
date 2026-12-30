"""Compare the chunked OPD and Δ-OPD objectives and gradients with dense autograd."""

import pytest
import torch

from delta_loss import reverse_topk_loss, routed_topk_loss


@pytest.mark.parametrize("chunk_size", [1, 3, 10])
def test_routed_gradient(chunk_size):
    torch.manual_seed(31)
    logits = torch.randn(8, 13, requires_grad=True)
    teacher = torch.randn_like(logits).log_softmax(-1)
    old = (logits.detach() + 0.35 * torch.randn_like(logits)).log_softmax(-1)
    old_logq, s_ids = old.topk(5)
    logp, t_ids = teacher.topk(5)
    target = teacher.gather(-1, s_ids)
    route = torch.tensor([False, True, False, True, True, False, True, True])
    weights = torch.tensor([0.0, 0.5, 0.5, 1.0, 0.0, 0.3, 0.2, 1.0])
    rev, fwd = routed_topk_loss(logits, route, s_ids, target, old_logq, t_ids, logp, chunk_size=chunk_size)
    loss = torch.where(route, fwd, rev)
    grad = torch.autograd.grad(loss @ weights, logits)[0]

    logq = logits.log_softmax(-1)
    ratio = (logq.gather(-1, s_ids) - old_logq).exp()
    adv = (target - old_logq) * old_logq.softmax(-1)
    rkl = torch.maximum(-adv * ratio, -adv * ratio.clamp(0.8, 1.2))
    rkl = torch.where(adv < 0, torch.minimum(-3 * adv, rkl), rkl).sum(-1)
    fkl = (logp.exp() * (logp - logq.gather(-1, t_ids))).sum(-1)
    expected = torch.where(route, fkl, rkl)
    reference = torch.autograd.grad(expected @ weights, logits, retain_graph=True)[0]
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(grad, reference)
    assert grad[weights == 0].count_nonzero() == 0
    assert grad[1].count_nonzero() == logits.shape[-1]

    # Standard OPD uses only student candidates even when the live policy has moved.
    baseline = reverse_topk_loss(logits, s_ids, target, old_logq, chunk_size=chunk_size)
    torch.testing.assert_close(baseline, rkl)
    torch.testing.assert_close(
        torch.autograd.grad(baseline.sum(), logits)[0],
        torch.autograd.grad(rkl.sum(), logits)[0],
    )
