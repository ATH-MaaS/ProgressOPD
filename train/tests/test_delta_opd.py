"""CPU tests for Δ-OPD turn routing, normalization and packed response offsets."""

from __future__ import annotations

import pytest
import torch

import delta_opd as D
from episode_certify import build_turn_table
from turn_value_probe import mean_gold_logprob, slice_media_prefix


def _episode(spec):
    turns, s = [], 0
    for kind, n, dup in spec:
        e = s + n
        after = e + 2 if kind == D.KIND_CALL else None
        turns.append(D.Turn(s=s, e=e, after=after, dup=dup, kind=kind))
        s = after if after is not None else e
    return turns, s


def test_stall_route_and_no_budget():
    turns, _ = _episode([(D.KIND_CALL, 5, 0)] * 7 + [(D.KIND_ANSWER, 3, 0)])
    v = [0.0, 0.5] + [0.5] * 6 + [None]
    plans = D.plan_turns(turns, v)
    assert [p.z for p in plans[:7]] == [0, 1, 1, 1, 1, 1, 1]
    assert [p.route for p in plans[:7]] == [D.ROUTE_REV] + [D.ROUTE_FWD] * 6
    assert all(p.w == 1.0 for p in plans)


def test_repeat_is_a_stall_without_v():
    turns, _ = _episode([(D.KIND_CALL, 4, 0), (D.KIND_CALL, 4, 1), (D.KIND_ANSWER, 2, 0)])
    plans = D.plan_turns(turns, [None, None, None, None])
    assert (plans[0].z, plans[0].scored) == (0, False)
    assert (plans[1].z, plans[1].scored, plans[1].route) == (1, False, D.ROUTE_FWD)


@pytest.mark.parametrize("outcome", [0, 1, -1, None])
def test_only_a_certified_answer_is_supervised(outcome):
    turns, _ = _episode([(D.KIND_CALL, 4, 0), (D.KIND_ANSWER, 3, 0)])
    plans = D.plan_episode(turns, [0.0, -0.04, None], outcome)
    assert plans[0].route == D.ROUTE_FWD and plans[0].w == (0.0 if outcome == 1 else 1.0)
    assert plans[1].route == D.ROUTE_REV and plans[1].w == float(outcome == 1)


@pytest.mark.parametrize(
    "change,route", [(0.05, D.ROUTE_FWD), (-0.05, D.ROUTE_FWD), (-0.051, D.ROUTE_REV), (0.051, D.ROUTE_REV)]
)
def test_progress_threshold(change, route):
    turns, _ = _episode([(D.KIND_CALL, 2, 0), (D.KIND_ANSWER, 2, 0)])
    plans = D.plan_episode(turns, [0.0, change, None], 0)
    assert plans[0].route == route


def test_only_supervised_turns_set_the_mean_length():
    turns, n = _episode([(D.KIND_CALL, 2, 0), (D.KIND_CALL, 4, 0), (D.KIND_ANSWER, 3, 0)])
    plans = D.plan_episode(turns, [0.4, 0.39, 0.39, None], 1)
    # Strict comparison masks the first stall only. Both supervised turns have equal total weight.
    assert [p.w for p in plans] == [0, 1, 1]
    mean_len = D.mean_unit_len(D.supervised_turn_lengths(turns, plans))
    assert mean_len == 3.5
    route, weights, _ = D.row_weights(turns, plans, n, mean_len)
    assert weights[:4] == [0.0] * 4
    assert sum(weights[4:8]) == pytest.approx(mean_len)
    assert weights[8:10] == [0.0, 0.0]
    assert sum(weights) == pytest.approx(2 * mean_len)
    assert route[4] == D.ROUTE_FWD and route[10] == D.ROUTE_REV


@pytest.mark.parametrize("kind", [D.KIND_CAPPED, D.KIND_TRUNC, D.KIND_NO_CALL, D.KIND_CALL])
def test_incomplete_tail_has_no_target(kind):
    turns, _ = _episode([(kind, 2, 0)])
    plans = D.plan_episode(turns, [0.1, None], None)
    assert plans[-1].w == 0


def test_repeat_uses_normalized_tool_arguments():
    calls = {1: [("search", {"q": " x ", "n": 5})], 2: [("search", {"n": 5, "q": "x"})], 3: []}
    turns = build_turn_table(
        [1, 0, 2, 0, 3], [1, 0, 1, 0, 1], {"answered": 1}, lambda ids: ids[0], calls.get, None, 8
    )
    assert [t.dup for t in turns] == [0, 1, 0]
    plans = D.plan_episode(turns, [0.1, None, 0.9, None], 1)
    assert plans[1].route == D.ROUTE_FWD and plans[1].w == 1


def test_probe_predicts_only_reference_tokens():
    assert mean_gold_logprob(torch.tensor([-5, -2, -1, -9]), 2) == -1.5
    assert mean_gold_logprob(torch.zeros(2), 2) is None
    assert D.v_list_from_row([0, float("nan")], [1, 1], 2) == [0, None, None]


def test_media_prefix_excludes_later_reads():
    mm = {
        "image_grid_thw": torch.tensor([[1, 2, 2], [1, 2, 4]]),
        "pixel_values": torch.arange(12).reshape(-1, 1),
    }
    first = slice_media_prefix(mm, 1, 0, 2)
    assert first["pixel_values"].flatten().tolist() == list(range(4))
    assert slice_media_prefix(mm, 2, 0, 2) is None


def test_last_call_at_turn_limit_is_masked_without_an_answer():
    turns, n = _episode([(D.KIND_CALL, 1, 0), (D.KIND_CALL, 3, 0)])
    plans = D.plan_episode(turns, [0, 1, 2], D.LLM_EQ_UNKNOWN)
    assert [p.w for p in plans] == [1, 0]
    _, weights, tabled = D.row_weights(turns, plans, n, 1)
    assert weights == [1] + [0] * (n - 1)
    assert sum(tabled) == 4


def test_empty_padding_row_and_invalid_coverage():
    assert D.plan_episode([], [None], None) == []
    assert D.row_weights([], [], 1, D.mean_unit_len([])) == ([D.ROUTE_REV], [0.0], [False])
    with pytest.raises(ValueError, match="cover"):
        D.check_turn_table([D.Turn(0, 1)], 2, 2)
