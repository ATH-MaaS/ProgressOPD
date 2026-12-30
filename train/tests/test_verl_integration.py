"""Exercise the actual verl loss registration, two support sets and packed masking."""

from types import SimpleNamespace

import pytest
import torch

import delta_opd as D


@pytest.mark.parametrize("mode", ["reverse_kl_topk", "delta_opd"])
def test_packed_verl_update(mode):
    pytest.importorskip("ray")
    pytest.importorskip("datasets")
    from tensordict import TensorDict
    from verl.trainer.distillation.losses import distillation_ppo_loss
    from verl.trainer.distillation.teacher_scoring import score_teacher_on_student
    from verl.utils import tensordict_utils as tu
    from verl.workers.config import DistillationLossConfig

    import delta_patch  # noqa: F401  Register both losses when running pytest without sitecustomize.

    torch.manual_seed(11)
    delta = mode == "delta_opd"
    actor = SimpleNamespace(
        loss_agg_mode="token-mean",
        global_batch_info={},
        loss_scale_factor=None,
    )
    cfg = SimpleNamespace(
        distillation_loss=DistillationLossConfig(
            loss_mode=mode,
            topk=4,
            use_policy_gradient=False,
            use_task_rewards=False,
            loss_max_clamp=None,
        )
    )
    turns = [D.Turn(0, 2, 3), D.Turn(3, 4, 5, dup=1), D.Turn(5, 7, kind=D.KIND_ANSWER)]
    answer = [D.Turn(0, 1, kind=D.KIND_ANSWER)]
    data = TensorDict({}, batch_size=[2])

    def jagged(rows):
        return torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)

    data["prompts"] = jagged([[1, 2], [3, 4, 5]])
    data["responses"] = jagged([[1] * 7, [1]])
    data["response_mask"] = jagged([[1, 1, 0, 1, 0, 1, 1], [1]])
    if delta:
        data[D.V_KEY] = torch.tensor([[0.1, 0.09, 0.09, 0.0], [0.0, 0.0, 0.0, 0.0]])
        data[D.V_OK_KEY] = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0]])
        tu.assign_non_tensor(
            data,
            extra_fields=[
                {D.TURNS_KEY: D.turns_to_json(turns, 7, 5), D.LLM_EQ_KEY: 1},
                {D.TURNS_KEY: D.turns_to_json(answer, 1, 1), D.LLM_EQ_KEY: 0},
            ],
        )
    offsets = torch.tensor([0, 9, 13])
    logits = torch.randn(1, 13, 9, requires_grad=True)
    teacher = torch.randn_like(logits)

    def pack(fields):
        return {k: torch.nested.nested_tensor_from_jagged(v[0], offsets) for k, v in fields.items()}

    with torch.no_grad():
        tu.assign_non_tensor(data, opd_emit_student_topk=True)
        emitted = distillation_ppo_loss(actor, cfg, data=data, student_logits=logits)
        data.update(pack(emitted))
        zero, _ = distillation_ppo_loss(actor, cfg, data=data, model_output=emitted)
        assert zero.item() == 0
        scores = score_teacher_on_student(
            data=data, student_logits=teacher, top_k=4, include_teacher_topk=delta
        )
        if not delta:
            assert set(scores) == {"teacher_on_student_log_probs"}
        data.update(pack(scores))
    tu.assign_non_tensor(data, opd_emit_student_topk=False, global_batch_size=2)
    out = pack(distillation_ppo_loss(actor, cfg, data=data, student_logits=logits))
    loss, _ = distillation_ppo_loss(actor, cfg, data=data, model_output=out)
    raw = out["distillation_losses"].values()
    if delta:
        # Only the 1-token stall and 2-token certified answer are supervised.
        # All six response tokens still count in verl's denominator.
        fwd = out["dopd_fwd_losses"].values()
        expected = (fwd[4] + raw[6:8].mean()) * 1.5 / 6
        expected_active = [4, 6, 7]
    else:
        # All six student tokens carry equal weight across both trajectories.
        assert set(out) == {"distillation_losses"}
        expected_active = [1, 2, 4, 6, 7, 11]
        logq, ids = logits[0].detach().log_softmax(-1).topk(4)
        logp = teacher[0].log_softmax(-1).gather(-1, ids)
        expected = ((logq - logp) * logq.softmax(-1)).sum(-1)[expected_active].mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    active = (logits.grad[0].abs().sum(-1) > 0).nonzero().flatten().tolist()
    assert active == expected_active
    actor.loss_agg_mode = "seq-mean-token-sum"
    with pytest.raises(ValueError, match="token-mean"):
        distillation_ppo_loss(actor, cfg, data=data, student_logits=logits)
    actor.loss_agg_mode = "token-mean"
    if not delta:
        return
    data["response_mask"] = jagged([[1] * 7, [1]])
    with pytest.raises(RuntimeError, match="turn table|Turn table"):
        distillation_ppo_loss(actor, cfg, data=data, model_output=out)


def test_student_support_and_sequence_parallel_padding(monkeypatch):
    """Simulate four ranks for a packed sequence that needs padding and two chunks."""
    pytest.importorskip("ray")
    pytest.importorskip("datasets")
    from verl.trainer.distillation.teacher_scoring import _sp_local
    from verl.utils import ulysses

    import delta_patch as patch
    from delta_loss import DEFAULT_CHUNK_SIZE

    n = DEFAULT_CHUNK_SIZE + 1
    logits = torch.randn(1, n, 8, dtype=torch.bfloat16)
    with torch.no_grad():
        emitted = patch.emit_student_topk(logits, SimpleNamespace(distillation_loss=SimpleNamespace(topk=4)))
    ids = logits.topk(4, dim=-1).indices
    torch.testing.assert_close(emitted[patch.KEY_S_IDS], ids)
    torch.testing.assert_close(emitted[patch.KEY_S_LOGP], logits.float().log_softmax(-1).gather(-1, ids))

    monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_world_size", lambda: 4)
    monkeypatch.setattr(ulysses.dist, "get_world_size", lambda group: 4)
    width = (n + 3) // 4
    padded_ids = torch.nn.functional.pad(ids[0], (0, 0, 0, width * 4 - n))
    weights = torch.arange(1, n + 1)
    padded_weights = torch.nn.functional.pad(weights, (0, width * 4 - n))
    for rank in range(4):
        monkeypatch.setattr(ulysses, "get_ulysses_sequence_parallel_rank", lambda rank=rank: rank)
        sl = slice(rank * width, (rank + 1) * width)
        torch.testing.assert_close(_sp_local(ids, width)[0], padded_ids[sl])
        torch.testing.assert_close(patch._as_sp_local(ids, width)[0], padded_ids[sl])
        torch.testing.assert_close(patch._as_sp_local(weights[:, None], width)[0, :, 0], padded_weights[sl])
