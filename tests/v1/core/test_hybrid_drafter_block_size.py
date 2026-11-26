# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A hybrid target with a drafter whose KV page does not divide the target's.

The shape is a Qwen4Exp-class model at TP 4 with INT8 per-token-head KV and a
DFlash drafter: full attention with 1 KV head of 256 (544 bytes per token with
the inline scales), drafter sliding-window attention with 2 KV heads of 128
(576 bytes per token), GDN state pages of about 0.8 MB. Neither attention page
divides the other, so the hybrid block must be sized for the larger page rather
than their lcm, and planning must end with one block size for every group.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import create_vllm_config
from vllm.model_executor.models import ModelRegistry
from vllm.platforms.interface import Platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    get_kv_quant_mode,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test

TARGET_KV_HEADS, TARGET_HEAD_SIZE = 1, 256
DRAFT_KV_HEADS, DRAFT_HEAD_SIZE = 2, 128
GDN_STATE_SHAPES = ((818, 512),)  # 837,632 bytes in float16
NUM_FULL_ATTN, NUM_GDN, NUM_DRAFT = 12, 36, 5
DRAFT_SLIDING_WINDOW = 2048
MAX_NUM_BATCHED_TOKENS = 6144


class _Int8PerTokenHeadBackend:
    """Flash attention as XPU builds it for INT8 per-token-head KV: the Triton
    backend's page with inline scales, kernel blocks in multiples of 64."""

    @staticmethod
    def get_name():
        return "MOCK_INT8_PTH"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None):
        return [MultipleOf(64)]

    @staticmethod
    def customize_spec(spec: AttentionSpec) -> AttentionSpec:
        return TritonAttentionBackend.customize_spec(spec)


class _HybridModel:
    @staticmethod
    def get_mamba_specs_from_config(vllm_config):
        return [_gdn_spec(block_size=-1)]


def _gdn_spec(block_size: int, page_size_padded: int | None = None) -> MambaSpec:
    return MambaSpec(
        block_size=block_size,
        shapes=GDN_STATE_SHAPES,
        dtypes=(torch.float16,),
        page_size_padded=page_size_padded,
    )


def _attn_spec(block_size: int, num_kv_heads: int, head_size: int) -> AttentionSpec:
    return _Int8PerTokenHeadBackend.customize_spec(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.int8,
            kv_quant_mode=get_kv_quant_mode("int8_per_token_head"),
        )
    )


@pytest.fixture
def aligned_config(monkeypatch):
    """Run the platform's hybrid block alignment for the target + drafter."""
    vllm_config = create_vllm_config(model_name="Qwen/Qwen3.5-0.8B")
    model_config = vllm_config.model_config
    monkeypatch.setattr(
        type(model_config), "get_num_kv_heads", lambda self, pc: TARGET_KV_HEADS
    )
    monkeypatch.setattr(
        type(model_config), "get_head_size", lambda self: TARGET_HEAD_SIZE
    )
    monkeypatch.setattr(
        ModelRegistry,
        "resolve_model_cls",
        lambda architectures, model_config: (_HybridModel, "HybridModel"),
    )
    draft = SimpleNamespace(
        use_mla=False,
        get_num_kv_heads=lambda parallel_config: DRAFT_KV_HEADS,
        get_head_size=lambda: DRAFT_HEAD_SIZE,
    )
    vllm_config.speculative_config = SimpleNamespace(
        draft_model_config=draft, draft_parallel_config=None, num_speculative_tokens=7
    )
    cache_config = vllm_config.cache_config
    cache_config.cache_dtype = "int8_per_token_head"
    cache_config.enable_prefix_caching = True
    Platform._align_hybrid_block_size(vllm_config, _Int8PerTokenHeadBackend)
    return vllm_config


def _layer_configs(vllm_config):
    cache_config = vllm_config.cache_config
    block_size = cache_config.block_size
    layer_configs = {}
    for i in range(NUM_FULL_ATTN):
        layer_configs[f"model.layers.{4 * i + 3}.self_attn.attn"] = (
            FullAttentionManager.layer_config(
                _attn_spec(block_size, TARGET_KV_HEADS, TARGET_HEAD_SIZE)
            )
        )
    for i in range(NUM_GDN):
        layer_configs[f"model.layers.{i + i // 3}.linear_attn"] = (
            MambaManager.layer_config(
                _gdn_spec(
                    cache_config.mamba_block_size, cache_config.mamba_page_size_padded
                ),
                enable_prefix_caching=True,
            )
        )
    for i in range(NUM_DRAFT):
        layer_configs[f"draft_model.layers.{i}.self_attn.attn"] = replace(
            SlidingWindowManager.layer_config(
                _attn_spec(block_size, DRAFT_KV_HEADS, DRAFT_HEAD_SIZE),
                sliding_window=DRAFT_SLIDING_WINDOW,
            ),
            is_draft=True,
        )
    return layer_configs


def _plan(vllm_config, num_blocks: int = 4000):
    groups = get_kv_cache_groups(vllm_config, _layer_configs(vllm_config))
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks, kv_cache_tensors=[], kv_cache_groups=groups
    )
    scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    return kv_cache_config, scheduler_block_size, hash_block_size


def test_block_is_sized_for_the_larger_attention_page(aligned_config):
    """The hybrid block covers the GDN page with the drafter's 576-byte page,
    not with lcm(544, 576) = 9792 bytes, which would leave a 128-token block."""
    cache_config = aligned_config.cache_config
    target_page = _attn_spec(1, TARGET_KV_HEADS, TARGET_HEAD_SIZE).page_size_bytes
    draft_page = _attn_spec(1, DRAFT_KV_HEADS, DRAFT_HEAD_SIZE).page_size_bytes
    assert (target_page, draft_page) == (544, 576)
    gdn_page = _gdn_spec(block_size=-1).page_size_bytes

    block_size = cache_config.block_size
    assert cache_config.mamba_page_size_padded == block_size * draft_page
    assert block_size == 64 * math.ceil(gdn_page / (64 * draft_page))
    assert cache_config.mamba_block_size == block_size


def test_planned_groups_share_one_block_size(aligned_config):
    """Every group, target attention, drafter and GDN state, keeps the hybrid
    block, so the scheduler block is that block and not an lcm of several."""
    block_size = aligned_config.cache_config.block_size
    kv_cache_config, scheduler_block_size, hash_block_size = _plan(aligned_config)

    group_block_sizes = {g.block_size for g in kv_cache_config.kv_cache_groups}
    assert group_block_sizes == {block_size}
    assert scheduler_block_size == hash_block_size == block_size
    # The scheduler block stays below a long agent prompt.
    assert scheduler_block_size <= 1600


def _prefill(manager: KVCacheManager, request: Request, chunk_align: int) -> int:
    """Prefill as the Mamba-aligned scheduler does: chunks of the token budget,
    each but the last ending on the cache block; return the prefix-cache hit."""
    blocks, hit, _ = manager.get_computed_blocks(request)
    num_computed = hit
    prefix_hit: tuple = (hit, blocks)
    prompt_len = request.num_prompt_tokens
    while num_computed < prompt_len:
        end = min(num_computed + MAX_NUM_BATCHED_TOKENS, prompt_len)
        if end < prompt_len:
            end = end // chunk_align * chunk_align
        manager.new_step_starts()
        assert manager.allocate_slots(request, end - num_computed, *prefix_hit)
        prefix_hit = ()
        request.num_computed_tokens = num_computed = end
    return hit


def _request(request_id: str, prompt: list[int], hash_block_size: int) -> Request:
    sampling_params = SamplingParams(max_tokens=16)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_block_size, sha256),
    )


def test_repeated_long_prompt_hits_the_prefix_cache(aligned_config):
    """A resent ~41K-token prompt reuses most of its prefix: attention and GDN
    groups agree on a boundary where the first request left a GDN state."""
    init_none_hash(sha256)
    kv_cache_config, scheduler_block_size, hash_block_size = _plan(aligned_config)
    manager = KVCacheManager(
        kv_cache_config,
        max_model_len=65536,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        enable_caching=True,
    )
    chunk_align = aligned_config.cache_config.block_size
    prompt = [(i * 7919) % 50000 for i in range(41_500)]

    first = _request("first", prompt, hash_block_size)
    assert _prefill(manager, first, chunk_align) == 0
    manager.free(first)

    again = _request("again", prompt + [1, 2, 3], hash_block_size)
    hit = _prefill(manager, again, chunk_align)
    assert hit > 0
    assert hit % scheduler_block_size == 0
    assert hit >= len(prompt) - MAX_NUM_BATCHED_TOKENS - scheduler_block_size
