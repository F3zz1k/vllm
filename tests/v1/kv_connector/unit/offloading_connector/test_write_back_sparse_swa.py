# SPDX-License-Identifier: Apache-2.0
"""[B70] Write-back band on a model with sliding windows and no recurrent state
(Muse Glimmer: SWA + full attention, a DFlash drafter with its own SWA group).

With sparse SWA retention (prefix_cache_retention_interval=0, the default) the
GPU keeps a sliding-window group's window only at reachable boundaries, so the
band must name a run whose windows are the ones the GPU kept."""

import pytest
import torch

import vllm.distributed.kv_transfer.kv_connector.v1.offloading.write_back_band as band_mod
from tests.v1.kv_connector.unit.offloading_connector.utils import (
    generate_store_output,
    make_kv_cache_group,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.platforms import current_platform
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import LookupResult

SPEC = dict(num_kv_heads=1, head_size=1, dtype=torch.float32)


def _groups(drafter: int):
    groups = [
        make_kv_cache_group(["full"], AttentionSpec(block_size=16, **SPEC)),
        make_kv_cache_group(
            ["swa"], sliding_window_layer(block_size=16, sliding_window=32, **SPEC)
        ),
    ]
    if drafter:
        groups.append(
            make_kv_cache_group(
                ["draft"],
                DFlashSlidingWindowManager.layer_config(
                    AttentionSpec(block_size=drafter, **SPEC),
                    sliding_window=32,
                    num_speculative_tokens=0,
                ),
            )
        )
    return groups


# drafter: 0 = none; 4 = Glimmer's shape (drafter blocks finer than the 16-token
# alignment); 16 = drafter blocks as large as the alignment.
@pytest.mark.parametrize("drafter", [0, 4, 16])
def test_band_keeps_a_restorable_run_for_sparse_swa_without_state(
    request_runner, monkeypatch, drafter
):
    monkeypatch.setattr(band_mod, "WRITE_BACK", True)
    # The hybrid KV cache manager is an accelerator capability; a device-less
    # test process resolves no accelerator platform.
    monkeypatch.setattr(
        type(current_platform), "support_hybrid_kv_cache", classmethod(lambda cls: True)
    )
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=400,
        async_scheduling=False,
        kv_cache_groups=_groups(drafter),
        retention_interval=0,
    )
    band = runner.connector_scheduler
    assert band.config.retention_interval == 0
    store = lambda keys, req_context, trigger, **_: generate_store_output(keys)  # noqa: E731
    runner.manager.prepare_store.side_effect = store
    runner.new_request(token_ids=list(range(100)))  # replay boundary 99 -> 96
    runner.run(decoded_tokens=[0])
    runner.manager.prepare_store.side_effect = store
    runner.run(decoded_tokens=[EOS_TOKEN_ID])
    counts = dict(band._wb_counts)
    print("band counts", {k: v for k, v in counts.items() if v})
    assert counts.get("run_unrestorable_dropped", 0) == 0, counts
    assert band._run_keys, "the finished request left no run for the band to write"


def test_sparse_swa_drafter_window_is_stored_and_looked_up(request_runner, monkeypatch):
    """A resend restores at the replay boundary: the lookup asks for the
    drafter window ending at the request's last token, which is what the GPU
    cached and stored, not the plain window ending at the hit (one chunk
    further back, never cached)."""
    monkeypatch.setattr(
        type(current_platform), "support_hybrid_kv_cache", classmethod(lambda cls: True)
    )
    runner = request_runner(
        block_size=4,
        num_gpu_blocks=400,
        async_scheduling=False,
        kv_cache_groups=_groups(4),
        retention_interval=0,
    )
    prompt = list(range(100))  # replay boundary 99 -> hit 96
    # Full attention 0-5; SWA window 2 chunks ending at 96; drafter blocks from
    # (100 - reach 31) // 4 = 17 up to 96 // 4.
    expected = (
        *[(0, i) for i in range(6)],
        (1, 4),
        (1, 5),
        *[(2, i) for i in range(17, 24)],
    )
    store = lambda keys, req_context, trigger, **_: generate_store_output(keys)  # noqa: E731
    runner.new_request(token_ids=prompt)
    runner.manager.prepare_store.side_effect = store
    runner.run(decoded_tokens=[0])
    runner.manager.prepare_store.side_effect = store
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_stored=expected)

    runner.scheduler.reset_prefix_cache()
    runner.new_request(token_ids=prompt)
    runner.manager.lookup.side_effect = lambda key, ctx: (
        LookupResult.HIT if (key, 0) in runner.offloaded else LookupResult.MISS
    )
    runner.run(decoded_tokens=[EOS_TOKEN_ID], expected_loaded=expected)
