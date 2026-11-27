# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The QSA prefill scratch is reserved before the memory profile ends.

The memory profile run has no attention metadata, so it never runs a prefill.
The scratch must therefore be allocated and held outside the prefill call, or
the KV pool takes the memory the first long prefill then needs.
"""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as ops

MB = 1024 * 1024


@pytest.fixture(autouse=True)
def _small_budget(monkeypatch):
    monkeypatch.setenv("VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", "2")
    monkeypatch.setattr(ops, "_prefill_scratch", {})


def _held_bytes() -> int:
    return sum(t.nbytes for pair in ops._prefill_scratch.values() for t in pair)


class _AllocationLog:
    """Records every torch.empty / Tensor.new_empty request, in bytes."""

    def __init__(self, monkeypatch):
        self.sizes: list[int] = []
        real_empty = torch.empty
        real_new_empty = torch.Tensor.new_empty

        def empty(*size, dtype=None, **kwargs):
            out = real_empty(*size, dtype=dtype, **kwargs)
            self.sizes.append(out.nbytes)
            return out

        def new_empty(tensor, *size, **kwargs):
            out = real_new_empty(tensor, *size, **kwargs)
            self.sizes.append(out.nbytes)
            return out

        monkeypatch.setattr(torch, "empty", empty)
        monkeypatch.setattr(torch.Tensor, "new_empty", new_empty)

    def large(self, floor: int = MB) -> list[int]:
        return [s for s in self.sizes if s >= floor]


def test_reserve_holds_budget_and_topk_workspace():
    logits, topk = ops.reserve_qsa_prefill_scratch("cpu")
    # The profile run counts what stays allocated: the logits budget plus the
    # top-k workspace.
    assert logits.nbytes == 2 * MB
    assert topk.nbytes == ops._TOPK_WORKSPACE_BYTES
    assert _held_bytes() == 2 * MB + ops._TOPK_WORKSPACE_BYTES


def test_reserve_is_idempotent_and_shared(monkeypatch):
    first = ops.reserve_qsa_prefill_scratch("cpu")
    log = _AllocationLog(monkeypatch)
    # Every layer, the profile run's dummy branch and each prefill ask again.
    for _ in range(10):
        again = ops.reserve_qsa_prefill_scratch("cpu")
        assert again[0] is first[0] and again[1] is first[1]
    assert log.large() == []


def test_reserve_grows_only_for_a_wider_row():
    small = ops.reserve_qsa_prefill_scratch("cpu")
    wider = ops.reserve_qsa_prefill_scratch("cpu", max_columns=3 * MB)
    assert wider[0].nbytes == 12 * MB
    assert small[0] is not wider[0]
    # The old pair is released: one pair is held per device.
    assert _held_bytes() == 12 * MB + ops._TOPK_WORKSPACE_BYTES
    # A narrower request keeps the grown scratch.
    assert ops.reserve_qsa_prefill_scratch("cpu")[0] is wider[0]


def test_prefill_allocates_nothing_after_the_profile(monkeypatch):
    heads, dim, page, pages, ratio, topk = 4, 8, 16, 8, 4, 32
    rows = 40
    q = torch.zeros(rows, heads, dim, dtype=torch.bfloat16)
    k_cache = torch.zeros(pages, page, 1, dim, dtype=torch.bfloat16)
    page_table = torch.zeros(1, pages, dtype=torch.int32)
    query_start_loc = torch.tensor([0, rows], dtype=torch.int32)
    visible = torch.full((rows,), 4, dtype=torch.int32)
    block_indices = torch.zeros(rows, topk // ratio, dtype=torch.int32)

    seen = []

    def fake_logits(*args, num_queries, **_):
        workspace, width = args[5], args[7]
        seen.append(workspace)
        return workspace[: num_queries * width].view(num_queries, width)

    monkeypatch.setattr(ops, "_prefill_logits", fake_logits)
    monkeypatch.setattr(ops, "_topk", lambda *a, **k: seen.append(a[5]))

    # The memory profile: no prefill runs, the reservation is all it sees.
    reserved = ops.reserve_qsa_prefill_scratch(q.device)
    log = _AllocationLog(monkeypatch)

    for _ in range(3):  # three prefill steps, many layers each
        ops.qsa_select_paged_prefill(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible,
            topk,
            ratio,
            rows,
            block_indices,
            rows * ratio,
        )

    assert log.large() == []  # no per-call scratch, nothing for the KV pool to take
    assert seen and all(t is reserved[0] or t is reserved[1] for t in seen)
    assert _held_bytes() == reserved[0].nbytes + reserved[1].nbytes
