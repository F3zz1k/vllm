# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SYCL GDN prefill checkpoints (VLLM_XPU_GDN_PREFILL_CHECKPOINTS).

With the switch on, the fused SYCL GDN op writes the prompt's last prefix-cache
state from inside the final prefill chunk, so the scheduler stops splitting
that chunk at the boundary. The shape is a Qwen4Exp-class hybrid as it is
planned on XPU: one 1472-token block for every group, a 6144-token budget, a
~41K-token prompt.
"""

import importlib
import sys
import types
from types import SimpleNamespace

import pytest
import torch

from tests.v1.attention.utils import create_vllm_config
from tests.v1.core.test_hybrid_drafter_block_size import (
    DRAFT_HEAD_SIZE,
    DRAFT_KV_HEADS,
    TARGET_HEAD_SIZE,
    TARGET_KV_HEADS,
    _HybridModel,
    _Int8PerTokenHeadBackend,
)
from tests.v1.core.test_prefix_caching import make_request
from vllm import envs
from vllm.model_executor.layers.mamba import abstract as mamba_abstract
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.model_executor.models import ModelRegistry
from vllm.platforms.interface import Platform
from vllm.utils.hashing import sha256
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec

from .utils import new_kv_cache_group

pytestmark = pytest.mark.cpu_test

BLOCK = 1472  # the hybrid block of the serving shape, 23 x 64
BUDGET = 6144
MAMBA_GROUP_ID = 1


# ---------------------------------------------------------------- the switch


@pytest.mark.parametrize("switch", [False, True])
def test_sycl_alignment_follows_the_switch(monkeypatch, switch: bool) -> None:
    monkeypatch.setattr(envs, "VLLM_XPU_GDN_PREFILL_CHECKPOINTS", switch)
    monkeypatch.setattr(gdn, "xpu_gdn_kernel_exports_checkpoints", lambda: True)
    expected = gdn.SYCL_GDN_CHECKPOINT_ALIGNMENT if switch else None
    assert gdn.sycl_gdn_prefill_checkpoint_alignment() == expected


def test_switch_refuses_a_kernel_without_checkpoints(monkeypatch) -> None:
    monkeypatch.setattr(envs, "VLLM_XPU_GDN_PREFILL_CHECKPOINTS", True)
    monkeypatch.setattr(gdn, "xpu_gdn_kernel_exports_checkpoints", lambda: False)
    with pytest.raises(ValueError, match="VLLM_XPU_GDN_PREFILL_CHECKPOINTS"):
        gdn.sycl_gdn_prefill_checkpoint_alignment()


def test_off_switch_never_inspects_the_kernel(monkeypatch) -> None:
    monkeypatch.setattr(envs, "VLLM_XPU_GDN_PREFILL_CHECKPOINTS", False)

    def _probe() -> bool:
        raise AssertionError("the kernel schema is read only with the switch on")

    monkeypatch.setattr(gdn, "xpu_gdn_kernel_exports_checkpoints", _probe)
    assert gdn.sycl_gdn_prefill_checkpoint_alignment() is None


# ------------------------------------------------------ the op's checkpoint args


@pytest.fixture(scope="module")
def xpu_ops():
    """vllm._xpu_ops imported once over stand-ins of the kernels' modules (it
    registers custom ops at import, so it cannot import twice)."""
    fai = types.ModuleType("vllm_xpu_kernels.flash_attn_interface")
    fai.flash_attn_varlen_func = lambda **kwargs: None
    rotary = types.ModuleType("vllm_xpu_kernels.rotary")
    rotary.apply_rotary_emb = lambda *a, **k: None
    pkg = types.ModuleType("vllm_xpu_kernels")
    pkg.flash_attn_interface = fai
    pkg.rotary = rotary
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "vllm_xpu_kernels", pkg)
        mp.setitem(sys.modules, "vllm_xpu_kernels.flash_attn_interface", fai)
        mp.setitem(sys.modules, "vllm_xpu_kernels.rotary", rotary)
        yield sys.modules.get("vllm._xpu_ops") or importlib.import_module(
            "vllm._xpu_ops"
        )


class _Calls:
    def __init__(self) -> None:
        self.kwargs: list[dict] = []

    def __call__(self, *args, **kwargs) -> None:
        self.kwargs.append(kwargs)


def _run_xpu_impl(xpu_ops, monkeypatch, checkpoint, num_rows: int) -> dict:
    layer = SimpleNamespace(
        prefix="layer",
        conv1d=SimpleNamespace(weight=torch.zeros(8, 1, 4), bias=None),
        kv_cache=(torch.zeros(1), torch.zeros(1)),
        num_k_heads=1,
        num_v_heads=1,
        head_k_dim=4,
        head_v_dim=4,
        activation="silu",
        A_log=torch.zeros(1),
        dt_bias=torch.zeros(1),
        tp_size=1,
        gqa_interleaved_layout=False,
    )
    metadata = object.__new__(GDNAttentionMetadata)
    for name, value in dict(
        num_actual_tokens=num_rows * 100,
        num_accepted_tokens=None,
        num_prefills=num_rows,
        num_decodes=0,
        num_spec_decodes=0,
        has_initial_state=None,
        non_spec_query_start_loc=torch.arange(num_rows + 1, dtype=torch.int32),
        non_spec_token_indx=None,
        non_spec_state_indices_tensor=torch.arange(num_rows, dtype=torch.int32),
        spec_query_start_loc=None,
        spec_token_indx=None,
        spec_state_indices_tensor=None,
        spec_sequence_masks=None,
        checkpoint=checkpoint,
    ).items():
        object.__setattr__(metadata, name, value)
    context = SimpleNamespace(
        no_compile_layers={"layer": layer}, attn_metadata={"layer": metadata}
    )
    import vllm.forward_context

    monkeypatch.setattr(vllm.forward_context, "get_forward_context", lambda: context)
    calls = _Calls()
    monkeypatch.setattr(
        torch.ops, "_xpu_C", SimpleNamespace(gdn_attention=calls), raising=False
    )
    xpu_ops._gdn_attention_core_xpu_impl(
        torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1), "layer"
    )
    assert len(calls.kwargs) == 1
    return calls.kwargs[0]


def test_op_gets_no_checkpoint_args_without_a_checkpoint(xpu_ops, monkeypatch) -> None:
    kwargs = _run_xpu_impl(xpu_ops, monkeypatch, checkpoint=None, num_rows=2)
    assert "checkpoint_offsets" not in kwargs
    assert "checkpoint_state_indices" not in kwargs


def test_op_gets_int32_checkpoint_args_padded_to_its_rows(xpu_ops, monkeypatch) -> None:
    checkpoint = MambaPrefillCheckpointMetadata(
        checkpoint_offsets=torch.tensor([0, 5888], dtype=torch.int32),
        state_indices=torch.tensor([0, 17], dtype=torch.int64),
    )
    # The op runs over 3 non-spec rows (a padded batch), the metadata has 2.
    kwargs = _run_xpu_impl(xpu_ops, monkeypatch, checkpoint=checkpoint, num_rows=3)
    offsets = kwargs["checkpoint_offsets"]
    indices = kwargs["checkpoint_state_indices"]
    assert offsets.dtype == indices.dtype == torch.int32
    assert offsets.tolist() == [0, 5888, 0]
    assert indices.tolist() == [0, 17, 0]


# ------------------------------------------------- block size with the switch


@pytest.mark.parametrize("gdn_alignment", [None, 64])
def test_hybrid_block_keeps_its_size(monkeypatch, gdn_alignment) -> None:
    """The SYCL alignment (64) divides the hybrid block, so turning the switch
    on keeps the 1472-token block the planner sizes for the drafter page."""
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
    # GDN at the SYCL alignment, the PLE short conv at 1 (it exports anywhere).
    monkeypatch.setattr(
        mamba_abstract,
        "get_mamba_prefill_checkpoint_alignment",
        lambda config: gdn_alignment,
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
    assert cache_config.block_size == cache_config.mamba_block_size == BLOCK


# --------------------------------------- scheduler + KV manager, switch off/on


def _manager(checkpoints: bool, retention_interval: int | None) -> KVCacheManager:
    config = KVCacheConfig(
        num_blocks=4000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full_layer"],
                AttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            new_kv_cache_group(
                ["gdn_layer"],
                MambaManager.layer_config(
                    MambaSpec(
                        block_size=BLOCK, shapes=((1, 1),), dtypes=(torch.float32,)
                    ),
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=int(checkpoints),
                    # The layers' grid: the Mamba block (no prefix match unit).
                    prefill_checkpoint_alignment=BLOCK if checkpoints else None,
                ),
            ),
        ],
        prefix_cache_retention_interval=retention_interval,
    )
    return KVCacheManager(
        config,
        max_model_len=65536,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        enable_caching=True,
    )


def _split(request, num_new_tokens: int, checkpoints: bool) -> int:
    """The real `Scheduler._mamba_block_aligned_split` on the serving shape."""
    stub = SimpleNamespace(
        block_size=BLOCK,
        cache_config=SimpleNamespace(block_size=BLOCK),
        num_hash_lookahead_tokens=0,
        max_num_scheduled_tokens=BUDGET,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        hash_block_size=BLOCK,
        mamba_has_prefill_checkpoint_blocks=checkpoints,
        mamba_prefill_checkpoint_alignment=BLOCK if checkpoints else None,
    )
    return Scheduler._mamba_block_aligned_split(stub, request, num_new_tokens)


def _prefill(manager: KVCacheManager, request, checkpoints: bool) -> list[int]:
    """Prefill as the scheduler and the SYCL op do; return the chunk ends.

    The op leaves the running slot at the chunk end and, when the manager
    reserved one, writes the checkpoint slot at the checkpoint position. Every
    hashed state block must hold the state its hash claims.
    """
    mamba = manager.coordinator.single_type_managers[MAMBA_GROUP_ID]
    state_at: dict[int, int] = {}
    ends: list[int] = []
    while request.num_computed_tokens < request.num_tokens:
        computed = request.num_computed_tokens
        num_new = _split(
            request, min(request.num_tokens - computed, BUDGET), checkpoints
        )
        assert num_new > 0
        manager.new_step_starts()
        assert manager.allocate_slots(request, num_new) is not None
        request.num_computed_tokens = end = computed + num_new
        ends.append(end)
        blocks = mamba.req_to_blocks[request.request_id]
        checkpoint = mamba._checkpoints.get(request.request_id)
        if checkpoint is not None:
            assert checkpoints, "a checkpoint was reserved with the switch off"
            position, idx = checkpoint
            state_at[blocks[idx].block_id] = position
        state_at[blocks[cdiv(end, BLOCK) - 1].block_id] = end
    for block in mamba.req_to_blocks[request.request_id]:
        if block.is_null or block.block_hash is None:
            continue
        assert state_at.get(block.block_id) == block.block_hash_num_tokens
    return ends


def _prompt(n: int, salt: int = 0) -> list[int]:
    return [(i * 7919 + salt) % 50000 for i in range(n)]


def _hit(manager: KVCacheManager, request_id: str, prompt: list[int]) -> int:
    request = make_request(request_id, prompt, BLOCK, sha256)
    _, hit = manager.get_computed_blocks(request)[:2]
    return hit


def _revisits(doc: list[int]) -> dict[str, tuple[int, list[int]]]:
    """Revisit prompts by name: (where they diverge from `doc`, the prompt)."""
    last_boundary = (len(doc) - 1) // BLOCK * BLOCK
    points = {
        # Same document, a new question after its end.
        "new_question": len(doc),
        # Diverges inside the final chunk, after the last boundary.
        "after_last_boundary": last_boundary + 100,
        # Diverges inside the final chunk, before the last boundary.
        "inside_final_chunk": 39_000,
        # Diverges in the middle of the document.
        "mid_document": 20_000,
    }
    return {
        name: (at, doc[:at] + _prompt(3000, salt=i + 1))
        for i, (name, at) in enumerate(points.items())
    }


def _measure(prompt_len: int, checkpoints: bool, retention_interval: int | None):
    init_none_hash(sha256)
    doc = _prompt(prompt_len)
    manager = _manager(checkpoints, retention_interval)
    first = make_request("first", doc, BLOCK, sha256)
    assert manager.get_computed_blocks(first)[1] == 0
    ends = _prefill(manager, first, checkpoints)
    manager.free(first)
    hits = {
        name: _hit(manager, name, prompt)
        for name, (_, prompt) in _revisits(doc).items()
    }
    return ends, hits


@pytest.mark.parametrize("retention_interval", [0, BLOCK, None])
@pytest.mark.parametrize(
    ("prompt_len", "final_chunk_fits"),
    # 35,328 + 6,144 = 41,472: the chunk from the last aligned end reaches the
    # end of a 41,400-token prompt, not of a 41,500-token one.
    [(41_400, True), (41_500, False)],
)
def test_switch_saves_the_tail_step_and_keeps_the_hits(
    prompt_len: int, final_chunk_fits: bool, retention_interval: int | None
) -> None:
    """On: when the chunk that ends the prompt fits the budget, it runs whole
    and the op writes the last boundary's state inside it; off splits it there,
    one step more. Otherwise both split alike. The revisits hit exactly as off:
    the op exports one state per row and step, at the boundary off splits at."""
    last_boundary = (prompt_len - 1) // BLOCK * BLOCK  # 41,216 for both
    ends_off, hits_off = _measure(prompt_len, False, retention_interval)
    ends_on, hits_on = _measure(prompt_len, True, retention_interval)

    assert ends_off[-2:] == [last_boundary, prompt_len]
    if final_chunk_fits:
        assert ends_on == ends_off[:-2] + [prompt_len]
    else:
        assert ends_on == ends_off

    assert hits_on == hits_off
    assert hits_on["new_question"] == last_boundary
    assert hits_on["after_last_boundary"] == last_boundary
    revisits = _revisits(_prompt(prompt_len))
    if retention_interval == 0:
        # Only the latest boundary is retained: a revisit diverging before it
        # misses the whole request, in both modes ("same doc, new question").
        assert hits_on["inside_final_chunk"] == 0
        assert hits_on["mid_document"] == 0
    else:
        # Retained states sit at aligned chunk ends only: the last one at or
        # below the divergence, in both modes.
        aligned_ends = [e for e in ends_off if e % BLOCK == 0]
        for name in ("inside_final_chunk", "mid_document"):
            at = revisits[name][0]
            assert hits_on[name] == max(e for e in aligned_ends if e <= at)
