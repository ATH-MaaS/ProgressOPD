# Copyright 2025 Bytedance Ltd. and/or its affiliates
# Copyright 2026 jiuxi, Alibaba Group -- this file is added by this project
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Teacher log-probabilities at the student's top-K ids and at its own top-K."""

from __future__ import annotations

from typing import Any, Optional

import torch
from tensordict import TensorDict

KEY_S_IDS = "student_top_k_ids"
KEY_S_LOGP = "student_top_k_log_probs"
KEY_T_ON_S = "teacher_on_student_log_probs"
KEY_T_IDS = "teacher_top_k_ids"
KEY_T_LOGP = "teacher_top_k_log_probs"

DEFAULT_CHUNK_SIZE = 1024


def _sp_local(tensor: torch.Tensor, expected_pos: int) -> torch.Tensor:
    """Bring a per-token batch tensor into the same frame as this rank's logits slice."""
    from verl.utils.ulysses import get_ulysses_sequence_parallel_world_size, slice_input_tensor

    if tensor.is_nested:
        tensor = tensor.values()
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(0)
    if get_ulysses_sequence_parallel_world_size() > 1:
        tensor = slice_input_tensor(tensor, dim=1)
    assert tensor.shape[1] == expected_pos, (
        f"position count mismatch after SP slice: {tensor.shape[1]} vs {expected_pos}"
    )
    return tensor


def teacher_on_student_log_probs(
    logits: torch.Tensor,
    student_ids: torch.Tensor,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> torch.Tensor:
    """log p at `student_ids`, normalised over the whole vocabulary."""
    assert logits.shape[0] == student_ids.shape[0], (logits.shape, student_ids.shape)
    out = []
    for start in range(0, logits.shape[0], chunk_size):
        stop = start + chunk_size
        chunk = logits[start:stop].float()
        ids = student_ids[start:stop]
        out.append(torch.gather(chunk, -1, ids) - torch.logsumexp(chunk, dim=-1, keepdim=True))
    return torch.cat(out, dim=0)


def teacher_top_k_log_probs(
    logits: torch.Tensor,
    top_k: int,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The teacher's own top-K ids and log-probabilities."""
    ids_out, logp_out = [], []
    for start in range(0, logits.shape[0], chunk_size):
        chunk = logits[start : start + chunk_size].float()
        top_logits, ids = torch.topk(chunk, k=top_k, dim=-1)
        logp_out.append(top_logits - torch.logsumexp(chunk, dim=-1, keepdim=True))
        ids_out.append(ids.to(torch.int64))
    return torch.cat(ids_out, dim=0), torch.cat(logp_out, dim=0)


def score_teacher_on_student(
    model_output: Optional[dict] = None,
    data: Optional[TensorDict] = None,
    dp_group=None,
    student_logits: Optional[torch.Tensor] = None,
    data_format: str = "thd",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    top_k: Optional[int] = None,
    include_teacher_topk: bool = True,
) -> Any:
    """Logits processor for the teacher forward; zero loss otherwise."""
    if student_logits is not None:
        n_pos = student_logits.shape[1]
        logits = student_logits[0]
        keys = data.keys() if data is not None else ()
        out: dict[str, torch.Tensor] = {}

        if top_k is None:
            assert KEY_S_IDS in keys, (
                "the teacher scorer needs top_k (distillation_loss.topk); neither that nor "
                "student_top_k_ids was available."
            )
            top_k = int(data[KEY_S_IDS].shape[-1])
        if include_teacher_topk:
            t_ids, t_logp = teacher_top_k_log_probs(logits, top_k, chunk_size=chunk_size)
            out[KEY_T_IDS] = t_ids.unsqueeze(0)
            out[KEY_T_LOGP] = t_logp.unsqueeze(0)

        if KEY_S_IDS in keys:
            ids = _sp_local(data[KEY_S_IDS], n_pos)
            out[KEY_T_ON_S] = teacher_on_student_log_probs(logits, ids[0], chunk_size=chunk_size).unsqueeze(0)
        return out

    assert not torch.is_grad_enabled(), (
        "the teacher scorer was called as a loss with gradients enabled; it has no loss to give."
    )
    return torch.zeros((), dtype=torch.float32, device=data["response_mask"].device), {}
