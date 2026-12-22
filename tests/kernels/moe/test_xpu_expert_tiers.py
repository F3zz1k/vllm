# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert slots in device and host tiers on XPU (--cpu-offload-per-expert):
the plan and the EPLB surface on CPU, the split layer on a card."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig
from vllm.distributed.eplb.expert_weights import TieredExpertWeight
from vllm.model_executor.layers.fused_moe import xpu_expert_tiers as xt
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import xpu_moe
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
from vllm.model_executor.layers.quantization import mxfp4
from vllm.model_executor.layers.quantization.auto_gptq import AutoGPTQMoEMethod

E, EP = 16, 2
NAME = "model.language_model.layers.3.mlp.experts"
HIDDEN, INTER, GROUP = 256, 128, 64


class _Linear:
    """ExpertMapManager stand-in: linear placement, E // EP slots per rank."""

    def __init__(self, rank: int):
        self.rank = rank

    def map_global_to_local(self, g: int) -> int:
        per = E // EP
        return (
            g - self.rank * per if self.rank * per <= g < (self.rank + 1) * per else -1
        )


class _GPTQ(AutoGPTQMoEMethod):
    """The real method's create_weights without its backend selection."""

    def __init__(self, bits: int = 4, group_size: int = GROUP):
        self.quant_config = SimpleNamespace(
            weight_bits=bits, pack_factor=32 // bits, group_size=group_size
        )
        self.moe = SimpleNamespace(w13_num_shards=2)


class _GPTQ8(_GPTQ):
    def __init__(self):
        super().__init__(bits=8)


class _MXFP4(mxfp4.Mxfp4MoEMethod):
    """The real method's create_weights without its backend selection."""

    def __init__(self, backend=Mxfp4MoeBackend.XPU, activation_key=None, bias=False):
        self.mxfp4_backend, self.activation_key = backend, activation_key
        self.moe = SimpleNamespace(w13_num_shards=1, has_bias=bias)


class OtherMoEMethod:
    pass


def _params() -> dict:
    return {
        "hidden_size": HIDDEN,
        "intermediate_size_per_partition": INTER,
        "params_dtype": torch.bfloat16,
    }


def _config(gb=1.0, per_expert=True, **kwargs) -> OffloadConfig:
    uva = UVAOffloadConfig(cpu_offload_gb=gb, cpu_offload_per_expert=per_expert)
    return OffloadConfig(uva=uva, **kwargs)


@pytest.fixture
def xpu(monkeypatch):
    monkeypatch.setattr(xt, "current_platform", SimpleNamespace(is_xpu=lambda: True))
    monkeypatch.setattr(
        "vllm.utils.platform_utils.is_uva_available", lambda: True, raising=True
    )
    monkeypatch.delenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", raising=False)
    return monkeypatch


def _vllm_config(config=None, eplb=True, layers=48, pp=1, store=None, **text):
    return SimpleNamespace(
        offload_config=config,
        parallel_config=SimpleNamespace(enable_eplb=eplb, pipeline_parallel_size=pp),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(num_hidden_layers=layers, **text)
        ),
        expert_store_config=store,
    )


def _tier(
    monkeypatch, config, rank=0, name=NAME, fast=3, method=_GPTQ, pinned=None, **kw
):
    vllm_config = _vllm_config(config, **kw)
    monkeypatch.setattr(
        "vllm.config.get_current_vllm_config_or_none", lambda: vllm_config
    )
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: vllm_config)
    # A budget that buys E // EP - fast slow slots per layer.
    quant_method = method()
    if isinstance(quant_method, (_GPTQ, _MXFP4)):
        bytes_each = xt.expert_bytes(quant_method, **_params())
        slow = E // EP - fast
        config.uva.cpu_offload_gb = (48 * slow * bytes_each + bytes_each // 2) / 2**30
        if pinned is not None:
            config.uva.cpu_offload_pinned_gb = (
                48 * pinned * bytes_each + bytes_each // 2
            ) / 2**30
    return xt.maybe_tier(
        name, SimpleNamespace(num_experts=E), _Linear(rank), quant_method, _params()
    )


def test_selected_only_with_the_flag_and_a_budget_on_xpu(xpu):
    assert xt.selects_expert_tiers(_config())
    assert not xt.selects_expert_tiers(_config(gb=0))
    assert not xt.selects_expert_tiers(_config(per_expert=False))
    assert not xt.selects_expert_tiers(
        _config(prefetch=PrefetchOffloadConfig(offload_group_size=4))
    )
    xpu.setattr(xt, "current_platform", SimpleNamespace(is_xpu=lambda: False))
    assert not xt.selects_expert_tiers(_config())


def test_refused_when_uva_is_disabled_or_unavailable(xpu):
    from vllm.model_executor.offloader import create_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    xpu.setenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA", "1")
    with pytest.raises(ValueError, match="VLLM_WEIGHT_OFFLOADING_DISABLE_UVA"):
        create_offloader(_config())
    # Without the flag the regular offloader takes it, with its copy fallback.
    offloader = create_offloader(_config(per_expert=False))
    assert isinstance(offloader, UVAOffloader) and not offloader.uva_offloading
    xpu.delenv("VLLM_WEIGHT_OFFLOADING_DISABLE_UVA")
    xpu.setattr("vllm.utils.platform_utils.is_uva_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        xt.selects_expert_tiers(_config())


def test_the_offloader_leaves_the_budget_to_the_slots(xpu):
    from vllm.model_executor.offloader import create_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    offloader = create_offloader(_config(gb=8))
    assert isinstance(offloader, UVAOffloader)
    assert offloader.cpu_offload_max_bytes == 0


def test_needs_eplb(xpu):
    with pytest.raises(ValueError, match="--enable-eplb"):
        _tier(xpu, _config(), eplb=False)


@pytest.mark.parametrize("method, fmt", [(_GPTQ, xt.GPTQ_INT4), (_MXFP4, xt.MXFP4)])
def test_expert_bytes_match_create_weights(method, fmt):
    layer = torch.nn.Module()
    with torch.device("meta"):
        method().create_weights(
            layer=layer, num_experts=1, weight_loader=None, **_params()
        )
    built = sum(
        p.numel() * p.element_size()
        for name, p in layer.named_parameters()
        if name in (*fmt.weights, *fmt.scales)
    )
    assert xt.expert_bytes(method(), **_params()) == built


def test_budget_keeps_one_fast_slot():
    assert xt.budget_slow_slots(1, 48, 2**20, 256) == 21
    assert xt.budget_slow_slots(1000, 48, 2**20, 256) == 255
    assert xt.budget_slow_slots(0.0001, 48, 2**20, 256) == 0


def test_slots_split_by_index_and_maps_cover_each_slot_once(xpu):
    for rank in range(EP):
        tiers = _tier(xpu, _config(), rank=rank)
        assert (tiers.num_local, tiers.num_fast, tiers.num_slow) == (8, 3, 5)
        fast_map, slow_map = xt._slot_maps(tiers.local_of, E, tiers.num_fast)
        own = range(rank * 8, rank * 8 + 8)
        assert [int(fast_map[g]) for g in own] == [0, 1, 2, -1, -1, -1, -1, -1]
        assert [int(slow_map[g]) for g in own] == [-1, -1, -1, 0, 1, 2, 3, 4]
        others = [g for g in range(E) if g not in own]
        assert all(int(fast_map[g]) == int(slow_map[g]) == -1 for g in others)


def test_no_tiers_outside_decoder_layers_or_for_other_methods(xpu):
    config = _config()
    assert _tier(xpu, config, name="mtp.layers.0.mlp.experts") is None
    assert _tier(xpu, config, method=OtherMoEMethod) is None
    assert _tier(xpu, config, method=_GPTQ8) is None


@pytest.mark.parametrize("draft", [{}, {"layers": 1, "eplb": False}])
def test_no_tiers_for_a_draft_numbered_after_the_target(xpu, draft):
    """A draft's MoE layer (Mistral 5 MTP: ``model.layers.<offset>``, built with
    the draft's config and EPLB off) stays in VRAM, whichever config is current."""
    config = _config()
    assert _tier(xpu, config, name="model.layers.47.mlp.experts") is not None
    assert _tier(xpu, config, name="model.layers.48.mlp.experts", **draft) is None


def test_mxfp4_enters_the_tiers_pinned_only(xpu):
    tiers = _tier(xpu, _config(), method=_MXFP4)
    assert tiers.expert_format is xt.MXFP4
    assert (tiers.num_fast, tiers.num_slow, tiers.num_host) == (3, 5, 0)
    # a pinned budget for every slot off the card leaves none to the CPU
    assert _tier(xpu, _config(), method=_MXFP4, pinned=5).num_host == 0
    with pytest.raises(ValueError, match="CPU does not compute MXFP4"):
        _tier(xpu, _config(), method=_MXFP4, pinned=4)
    with pytest.raises(ValueError, match="does not hold MXFP4"):
        _tier(
            xpu, _config(), method=_MXFP4, store=SimpleNamespace(enabled=True)
        )


@pytest.mark.parametrize(
    "kw, why",
    [
        ({"backend": Mxfp4MoeBackend.EMULATION}, "backend"),
        ({"activation_key": "mxfp4"}, "quantized activations"),
        ({"bias": True}, "bias"),
    ],
)
def test_other_mxfp4_experts_stay_in_vram(xpu, kw, why):
    fmt, reason = xt.tier_expert_format(_MXFP4(**kw))
    assert fmt is None and why in reason
    assert _tier(xpu, _config(), method=lambda: _MXFP4(**kw)) is None


def test_the_budget_is_divided_by_the_moe_layers_of_the_rank(xpu):
    import vllm.distributed.parallel_state as ps

    def is_moe(i):
        return i % 4 != 0

    assert xt._tiered_layers(_vllm_config()) == 48
    assert xt._tiered_layers(_vllm_config(is_moe_layer=is_moe)) == 36
    per_stage = []
    for stage in range(3):
        group = SimpleNamespace(rank_in_group=stage, world_size=3)
        xpu.setattr(ps, "get_pp_group", lambda group=group: group)
        assert xt._tiered_layers(_vllm_config(pp=3)) == 16
        per_stage.append(
            xt._tiered_layers(_vllm_config(pp=3, layers=50, is_moe_layer=is_moe))
        )
    assert sum(per_stage) == sum(map(is_moe, range(50)))


@pytest.mark.parametrize(
    "method, name", [(_GPTQ, "w13_qweight"), (_MXFP4, "w13_weight")]
)
def test_loader_routes_slow_slots_to_twins(xpu, method, name):
    tiers = _tier(xpu, _config(), method=method)
    layer = torch.nn.Module()
    w = torch.nn.Parameter(
        torch.zeros(tiers.num_fast, 4, 6, dtype=torch.int32), requires_grad=False
    )
    setattr(w, "is_transposed", True)  # noqa: B010 (a weight attr, not a field)
    layer.register_parameter(name, w)
    tiers.attach_twins(layer)
    twin = tiers.twins[name]
    assert twin.shape == (tiers.num_slow, 4, 6) and twin.device.type == "cpu"
    assert twin.is_transposed is True
    assert tiers.route(w, 2) == (w, 2)
    param, row = tiers.route(w, 4)  # slot 4 is the second slow slot
    assert param is twin and row == 1


def test_arena_packs_blocks_into_chunks(monkeypatch):
    monkeypatch.setattr(
        torch, "empty", lambda *a, pin_memory=False, **k: torch.zeros(*a, **k)
    )
    arena = xt._PinnedArena()
    arena.CHUNK = 1 << 16
    a = arena.empty((3, 1000), torch.uint8)
    b = arena.empty((5000,), torch.uint8)
    big = arena.empty((1 << 17,), torch.uint8)
    assert len(arena.chunks) == 2 and arena.total == (1 << 16) + (1 << 17)
    assert b.data_ptr() - a.data_ptr() == 4096
    assert big.numel() == 1 << 17


def test_arena_packs_large_tensors_within_its_budget(monkeypatch):
    # Mistral 5 Flash, 18 GiB per rank: 150 host experts in each of 11 layers
    monkeypatch.setattr(torch, "empty", lambda n, **k: _FakeChunk(n))
    arena = xt._PinnedArena()
    shapes = [(150, 1536, 3584), (150, 1536, 3584), (150, 7168, 48), (150, 1536, 224)]
    arena.budget = 11 * sum(torch.Size(s).numel() for s in shapes)
    for shape in shapes * 11:
        arena.empty(shape, torch.uint8)
    assert arena.budget / 2**30 < arena.gib <= 19


class _FakeChunk:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n

    def __getitem__(self, _):
        return self

    def view(self, _):
        return self


def test_remap_unrouted_uses_an_expert_this_rank_does_not_own():
    ids = torch.tensor([[-1, 3], [7, -1]])
    assert xt.remap_unrouted(ids, 16, 0).tolist() == [[15, 3], [7, 15]]
    assert xt.remap_unrouted(ids, 16, 1).tolist() == [[0, 3], [7, 0]]


# -- the experts object: built at weight processing, EPLB sees both tiers --------


class _FakeXpuFusedMoe:
    """Rebinds `.data` like `XpuFusedMoe.__init__` for int4; `apply` adds, per
    routed (token, expert) that its `expert_map` maps, the expert's first w2
    byte, so the two tiers' outputs can be told apart."""

    def __init__(self, w13, w13_scales, w13_bias, w2, w2_scales, w2_bias, **kw):
        if not hasattr(w13, "xpu_fused_moe"):
            for w in (w13, w2):
                w.data = (w.data ^ 0x88).view(torch.int8).clone()
            w13.xpu_fused_moe = True
        self.w13, self.w2 = w13, w2
        self.gemm1_wei_scales, self.gemm2_wei_scales = w13_scales, w2_scales
        self.expert_map = kw["expert_map"]

    def apply(self, output, hidden_states, topk_weights, topk_ids, **kw):
        output.zero_()
        rows = self.expert_map[topk_ids.long()]
        for t in range(topk_ids.shape[0]):
            for row in rows[t].tolist():
                if row >= 0:
                    output[t] += float(self.w2[row].reshape(-1)[0])


def _built_layer(monkeypatch, fast=2, local=5):
    """An XPU int4 layer with `fast` of its `local` slots on the device, after
    the method's post-load step and ExpertTiers.finalize (host memory faked)."""
    monkeypatch.setattr(xpu_moe, "XpuFusedMoe", _FakeXpuFusedMoe, raising=False)
    monkeypatch.setattr(xt, "_xpu_fused_moe", lambda: _FakeXpuFusedMoe)
    n, k = 4, 8

    def slot_bytes(slot):  # distinct per slot, as u4 before the s4 rebuild
        return torch.full((n, k // 2), 0x88 ^ (slot + 1), dtype=torch.uint8)

    layer = torch.nn.Module()
    layer.w13_qweight = torch.nn.Parameter(
        torch.stack([slot_bytes(s).repeat(2, 1) for s in range(fast)]),
        requires_grad=False,
    )
    layer.w2_qweight = torch.nn.Parameter(
        torch.stack([slot_bytes(s) for s in range(fast)]), requires_grad=False
    )
    layer.w13_scales = torch.nn.Parameter(
        torch.ones(fast, 2 * n, k // GROUP or 1).bfloat16(), requires_grad=False
    )
    layer.w2_scales = torch.nn.Parameter(
        torch.ones(fast, n, 1).bfloat16(), requires_grad=False
    )
    layer.w13_weight, layer.w2_weight = layer.w13_qweight, layer.w2_qweight
    layer.expert_map = None

    tiers = xt.ExpertTiers(NAME, {g: g for g in range(local)}, local, local, fast)
    slow = range(fast, local)
    tiers.slow = {
        "w13": torch.stack([(slot_bytes(s) ^ 0x88).repeat(2, 1) for s in slow]),
        "w2": torch.stack([slot_bytes(s) ^ 0x88 for s in slow]),
        "w13_scales": torch.ones(local - fast, 2 * n, 1).bfloat16(),
        "w2_scales": torch.ones(local - fast, n, 1).bfloat16(),
    }
    tiers.slow_views = dict(tiers.slow)  # CPU stands in for the UVA views
    fast_map, slow_map = xt._slot_maps(tiers.local_of, local, fast)
    tiers.fast_map, tiers.slow_map = fast_map, slow_map

    experts = object.__new__(xpu_moe.XPUExpertsWNA16)
    experts.moe_config = SimpleNamespace(
        experts_per_token=2,
        activation=MoEActivation.SILU,
        num_local_experts=local,
        ep_rank=0,
        ep_size=1,
    )
    experts.quant_config = SimpleNamespace(
        w1_scale=layer.w13_scales,
        w2_scale=layer.w2_scales,
        w1_bias=None,
        w2_bias=None,
        weight_quant_dtype="int4",
    )
    experts.gemm1_clamp_limit = None
    experts.fused_moe_impl = None
    experts.tiers = tiers
    return layer, experts, tiers


class _K018XpuFusedMoe:
    """`XpuFusedMoe` as of kernels 0.1.18 (#69826): the constructor only binds
    and `prepack_weights()` does the relayout, guarded by the marker the way
    the kernels' is."""

    def __init__(self, w13, w13_scales, w13_bias, w2, w2_scales, w2_bias, **kw):
        self.w13, self.w2 = w13, w2
        self.gemm1_wei_scales, self.gemm2_wei_scales = w13_scales, w2_scales
        self.expert_map = kw["expert_map"]
        self.prepacked = 0

    def prepack_weights(self) -> None:
        if hasattr(self.w13, "xpu_fused_moe"):
            return
        for w in (self.w13, self.w2):
            w.data = (w.data ^ 0x88).view(torch.int8).clone()
        self.w13.xpu_fused_moe = True
        self.prepacked += 1


class _BindOnlyFusedMoe(_K018XpuFusedMoe):
    """0.1.18 on MXFP4 weights: ``prepack_weights`` leaves them as loaded."""

    def __init__(self, w13, *args, **kw):
        super().__init__(w13, *args, **kw)
        self.built_from = w13.dtype  # the recipe is read from it

    def prepack_weights(self) -> None:
        self.prepacked += 1


class _PageableArena:
    def empty(self, shape, dtype):
        return torch.empty(shape, dtype=dtype)


def test_a_018_wheel_packs_the_fast_tier_once_and_never_the_slow(monkeypatch):
    """`impls` is the tier path's only pack site: the fast impl is packed at
    construction (before `_adopt_fast_rows`), the slow rows are not, and a
    second `finalize_weight_storage` does not pack the fast tier again."""
    layer, experts, tiers = _built_layer(monkeypatch)
    monkeypatch.setattr(xpu_moe, "XpuFusedMoe", _K018XpuFusedMoe, raising=False)
    monkeypatch.setattr(xt, "_xpu_fused_moe", lambda: _K018XpuFusedMoe)
    experts.finalize_weight_storage(layer)
    fast, slow = tiers._impls
    assert isinstance(fast, _K018XpuFusedMoe) and isinstance(slow, _K018XpuFusedMoe)
    assert fast.prepacked == 1
    assert slow.prepacked == 0
    # slot s holds signed bytes (s + 1): packed once, not twice (that is 0)
    assert [int(fast.w2[s].reshape(-1)[0]) for s in range(2)] == [1, 2]
    experts.finalize_weight_storage(layer)  # builds nothing new
    assert tiers._impls == (fast, slow)
    assert fast.prepacked == 1 and slow.prepacked == 0


def test_eplb_sees_both_tiers_as_the_kernel_tensors(monkeypatch):
    layer, experts, tiers = _built_layer(monkeypatch)
    experts.finalize_weight_storage(layer)  # what get_expert_weights runs first
    weights = experts.eplb_expert_weights(layer)
    assert weights is not None and len(weights) == 4
    assert all(isinstance(w, TieredExpertWeight) for w in weights)
    assert [w.tier_sizes for w in weights] == [(2, 3)] * 4
    fast, slow = tiers._impls
    w13 = weights[0]
    assert w13.parts[0].data_ptr() == fast.w13.data_ptr()  # after the s4 rebuild
    assert w13.parts[1].data_ptr() == slow.w13.data_ptr()
    assert w13.dtype == torch.int8
    # slot s holds signed bytes (s + 1) in both tiers, as one rows space
    w2 = weights[1]
    assert [int(w2[s][0]) for s in range(5)] == [1, 2, 3, 4, 5]


def test_eplb_moves_rows_across_the_tiers_the_kernels_read(monkeypatch):
    """A move between a fast and a slow slot, through EPLB's transfer code,
    lands in the tensors both impls read."""
    import numpy as np

    from vllm.distributed.eplb.rebalance_execute import (
        move_from_buffer,
        move_to_buffer,
    )

    class _LocalOnly:
        needs_recv_rows = False

        def set_transfer_context(self, *args) -> None:
            pass

        def execute(self) -> None:
            pass

    layer, experts, tiers = _built_layer(monkeypatch)
    experts.finalize_weight_storage(layer)
    weights = [w.view(torch.uint8) for w in experts.eplb_expert_weights(layer)]
    buffers = [torch.empty(w.shape, dtype=w.dtype) for w in weights]
    old = np.arange(5)
    new = np.array([4, 1, 2, 3, 0])  # swap slot 0 (fast) and slot 4 (slow)
    meta = move_to_buffer(5, old, new, weights, buffers, None, 0, _LocalOnly())
    move_from_buffer(weights, buffers, meta, new, 0)
    fast, slow = tiers._impls
    assert int(fast.w2[0].reshape(-1)[0]) == 5
    assert int(slow.w2[2].reshape(-1)[0]) == 1


def _mxfp4_layer(monkeypatch, data, fast, topk, limit, dev="cpu", cache=None):
    """A clamped MXFP4 layer with its first ``fast`` experts on ``dev`` and the
    others in pinned rows, as the loader and the method's post-load step leave
    it. ``data``: the four tensors of all experts, by parameter name."""
    local, inter, half = data["w13_weight"].shape
    tiers = xt.ExpertTiers(
        NAME, {g: g for g in range(local)}, local, local, fast,
        expert_format=xt.MXFP4, cache=cache,
    )  # fmt: skip
    layer, method = torch.nn.Module(), _MXFP4()
    with torch.device(dev):
        method.create_weights(
            layer, tiers.card_rows, 2 * half, inter, torch.bfloat16, weight_loader=None
        )
    tiers.attach_twins(layer)
    assert set(tiers.twins) == set(data)
    for name, rows in data.items():
        param = getattr(layer, name)
        param.data[:fast].copy_(rows[:fast])
        twin, row = tiers.route(param, fast)
        assert row == 0
        twin.data.copy_(rows[fast:])
    layer.expert_tiers, layer.expert_map = tiers, None
    layer._expert_routing_tables = lambda: None

    experts = object.__new__(xpu_moe.XPUExpertsMxFp4)
    experts.moe_config = SimpleNamespace(
        experts_per_token=topk,
        activation=MoEActivation.CLAMPED_RELU2_NO_MUL,
        activation_clamped_relu2_limit=limit,
        num_local_experts=local,
        ep_rank=0,
        ep_size=1,
    )
    experts.quant_config = SimpleNamespace(
        w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale
    )
    experts.gemm1_clamp_limit = None
    experts.fused_moe_impl = None
    experts.combine_mode = "rank"
    experts.keep_constants = lambda layer: None
    method.experts_cls = xpu_moe.XPUExpertsMxFp4
    method.get_fused_moe_quant_config = lambda layer: experts.quant_config
    monkeypatch.setattr(
        mxfp4,
        "make_mxfp4_moe_kernel",
        lambda **kw: SimpleNamespace(fused_experts=experts),
    )
    method._build_moe_kernel(layer)  # finalizes the tiers
    assert experts.tiers is tiers and experts.fused_moe_impl is None
    experts.finalize_weight_storage(layer)
    return layer, experts, tiers


def _mxfp4_bytes(experts, hidden, inter, seed=5):
    """Random E2M1 values and E8M0 exponents near 120."""
    gen = torch.Generator().manual_seed(seed)

    def draw(lo, hi, *shape):
        return torch.randint(lo, hi, shape, dtype=torch.uint8, generator=gen)

    return {
        "w13_weight": draw(0, 256, experts, inter, hidden // 2),
        "w13_weight_scale": draw(118, 123, experts, inter, hidden // 32),
        "w2_weight": draw(0, 256, experts, hidden, inter // 2),
        "w2_weight_scale": draw(118, 123, experts, hidden, inter // 32),
    }


def test_mxfp4_rows_are_the_loaded_bytes_in_both_tiers(monkeypatch):
    """The method's post-load step finalizes the tiers; both impls get the
    loaded bytes under the dtype the GEMM tells MXFP4 by, and EPLB gets them
    as plain bytes."""
    monkeypatch.setattr(xt, "_xpu_fused_moe", lambda: _BindOnlyFusedMoe)
    monkeypatch.setattr(xt, "_ARENA", _PageableArena())
    monkeypatch.setattr(
        "vllm.utils.torch_utils.get_accelerator_view_from_cpu_tensor", lambda t: t
    )
    data = _mxfp4_bytes(5, 64, 32)
    layer, experts, tiers = _mxfp4_layer(monkeypatch, data, 2, 2, 8.0)
    fast, slow = tiers._impls
    for impl, rows in ((fast, slice(0, 2)), (slow, slice(2, 5))):
        assert impl.built_from == impl.w13.dtype == torch.float4_e2m1fn_x2
        assert impl.w2.dtype == torch.float4_e2m1fn_x2
        for field in xpu_moe._STAGED_FIELDS:  # what a large step stages
            flag = getattr(getattr(impl, field), "_vllm_is_uva_offloaded", False)
            assert flag == (impl is slow)
        for got, name in (
            (impl.w13, "w13_weight"),
            (impl.gemm1_wei_scales, "w13_weight_scale"),
            (impl.w2, "w2_weight"),
            (impl.gemm2_wei_scales, "w2_weight_scale"),
        ):
            assert torch.equal(got.view(torch.uint8), data[name][rows])
    weights = experts.eplb_expert_weights(layer)
    assert [w.dtype for w in weights] == [torch.uint8] * 4
    assert [w.tier_sizes for w in weights] == [(2, 3)] * 4
    assert weights[1].parts[0].data_ptr() == layer.w2_weight.data_ptr()
    assert weights[1].parts[1].data_ptr() == tiers.slow["w2"].data_ptr()


def test_apply_sums_the_fast_and_the_slow_tier(monkeypatch):
    layer, experts, _ = _built_layer(monkeypatch)
    experts.finalize_weight_storage(layer)
    topk_ids = torch.tensor([[0, 4], [1, 3]], dtype=torch.int32)
    out = torch.empty(2, 3)
    experts.apply(
        output=out,
        hidden_states=torch.zeros(2, 3),
        w1=layer.w13_weight,
        w2=layer.w2_weight,
        topk_weights=torch.ones(2, 2),
        topk_ids=topk_ids,
        activation=MoEActivation.SILU,
        global_num_experts=5,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=torch.empty(0),
        workspace2=torch.empty(0),
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    # token 0: slot 0 (fast, 1) + slot 4 (slow, 5); token 1: 2 + 4
    assert out[:, 0].tolist() == [6.0, 6.0]


def _xpu_ready() -> bool:
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False
    try:
        from vllm_xpu_kernels.fused_moe_interface import FUSEDMOE_AVAILABLE
    except ImportError:
        return False
    return FUSEDMOE_AVAILABLE


@pytest.mark.skipif(not _xpu_ready(), reason="needs an XPU and its MoE kernels")
def test_split_layer_matches_the_resident_layer():
    """Fast slots in VRAM plus slow slots on pinned host views, summed, equal
    the layer with every expert in VRAM up to the order of the sum."""
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe, implement_zp

    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    dev = torch.device("xpu:0")
    e, k, inter, group, topk, tokens, fast = 32, 2560, 640, 128, 8, 24, 11
    gen = torch.Generator().manual_seed(5)
    w13 = torch.randint(
        0, 256, (e, 2 * inter, k // 2), dtype=torch.uint8, generator=gen
    )
    w2 = torch.randint(0, 256, (e, k, inter // 2), dtype=torch.uint8, generator=gen)
    s13 = (torch.rand(e, 2 * inter, k // group, generator=gen) * 4e-3 + 2e-3).to(
        torch.bfloat16
    )
    s2 = (torch.rand(e, k, inter // group, generator=gen) * 4e-3 + 2e-3).to(
        torch.bfloat16
    )
    ids = torch.stack([torch.randperm(e, generator=gen)[:topk] for _ in range(tokens)])
    weights = torch.softmax(torch.randn(tokens, topk, generator=gen), dim=-1)
    x = (torch.randn(tokens, k, generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    topk_w, topk_ids = weights.to(dev), ids.to(dev, torch.int32)

    full = XpuFusedMoe(
        w13=torch.nn.Parameter(w13.to(dev), requires_grad=False),
        w13_scales=s13.to(dev),
        w13_bias=None,
        w2=torch.nn.Parameter(w2.to(dev), requires_grad=False),
        w2_scales=s2.to(dev),
        w2_bias=None,
        n_experts_per_token=topk,
        activation="silu",
        num_experts=e,
    )
    ref = torch.empty_like(x)
    full.apply(ref, x, topk_w, topk_ids)

    tiers = xt.ExpertTiers(NAME, {g: g for g in range(e)}, e, e, fast)
    host = {
        "w13": torch.stack([implement_zp(w) for w in w13[fast:]]).pin_memory(),
        "w2": torch.stack([implement_zp(w) for w in w2[fast:]]).pin_memory(),
        "w13_scales": s13[fast:].contiguous().pin_memory(),
        "w2_scales": s2[fast:].contiguous().pin_memory(),
    }
    tiers.slow_views = {
        key: get_accelerator_view_from_cpu_tensor(t) for key, t in host.items()
    }
    fast_map, slow_map = xt._slot_maps(tiers.local_of, e, fast)
    tiers.fast_map, tiers.slow_map = fast_map.to(dev), slow_map.to(dev)
    hot, cold = tiers.impls(
        torch.nn.Parameter(w13[:fast].to(dev), requires_grad=False),
        s13[:fast].to(dev),
        torch.nn.Parameter(w2[:fast].to(dev), requires_grad=False),
        s2[:fast].to(dev),
        topk,
        "silu",
        None,
    )
    out, cold_out = torch.empty_like(x), torch.empty_like(x)
    hot.apply(out, x, topk_w, topk_ids)
    cold.apply(cold_out, x, topk_w, topk_ids)
    out.add_(cold_out)
    torch.xpu.synchronize()
    err = (out.float() - ref.float()).norm() / ref.float().norm()
    assert err < 1e-2, err
    tiered = tiers.eplb_weights()
    assert tiered[0].parts[1].data_ptr() == host["w13"].data_ptr()


def test_eplb_writes_into_the_slow_tier_drop_staged_copies(monkeypatch):
    """A row EPLB writes into a slow slot invalidates the offloader's staged
    copies; writes into fast slots do not."""
    import vllm.model_executor.offloader.base as offloader_base

    calls: list[int] = []
    monkeypatch.setattr(
        offloader_base,
        "get_offloader",
        lambda: SimpleNamespace(invalidate_staged=lambda: calls.append(1)),
    )
    layer, experts, _ = _built_layer(monkeypatch)
    experts.finalize_weight_storage(layer)
    w2 = experts.eplb_expert_weights(layer)[1]
    w2.rows_written([0, 1])
    assert calls == []
    w2.rows_written([1, 3])
    assert calls == [1]


@pytest.mark.skipif(not _xpu_ready(), reason="needs an XPU and its MoE kernels")
@pytest.mark.parametrize(
    "e, hidden, inter, splits",
    [(64, 1536, 7168, (24, 40)), (512, 128, 256, (200,))],
)
@torch.inference_mode()
def test_clamped_mxfp4_layer_does_not_depend_on_the_placement(
    monkeypatch, e, hidden, inter, splits
):
    """VLLM_XPU_MOE_COMBINE=rank on the card: the same bits for every expert in
    VRAM, split, or in pinned memory, read in place or staged, after rows
    crossed the tiers, and replayed from a captured graph. ``split`` is close.
    Slow rows viewed as int8 (decoded as int4) must not pass."""
    from vllm.model_executor.offloader import get_offloader, set_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    dev, topk, limit, batches = "xpu:0", 10, 2.0, (1, 24, 512, 8192)
    monkeypatch.setattr(xt, "_ARENA", xt._PinnedArena())
    # One more expert than is routed, last or first: it takes the row a tier
    # must have, so all the routed ones can sit in the other tier.
    data = _mxfp4_bytes(e + 2, hidden, inter)
    gen = torch.Generator().manual_seed(7)
    inputs = {}
    for t in batches:
        inputs[t] = (
            (torch.randn(t, hidden, generator=gen) * 0.5).to(torch.bfloat16).to(dev),
            torch.softmax(torch.randn(t, topk, generator=gen), dim=-1).to(dev),
            1 + torch.rand(t, e, generator=gen).topk(topk).indices.to(dev, torch.int32),
        )
        # token 0 of every batch routes to both ends of the expert range
        inputs[t][2][0] = 1 + torch.arange(topk, device=dev) * (e // topk)

    def run(built, t, mode="rank", ids=None):
        layer, experts, _ = built
        x, w, routed = inputs[t]
        experts.combine_mode = mode
        out = torch.empty_like(x)
        experts.apply(
            out, x, layer.w13_weight, layer.w2_weight, w,
            routed if ids is None else ids,
            MoEActivation.CLAMPED_RELU2_NO_MUL, e + 2,
            None, None, None, torch.empty(0), torch.empty(0), None, False,
        )  # fmt: skip
        return out

    built = {
        fast: _mxfp4_layer(monkeypatch, data, fast, topk, limit, dev)
        for fast in (e + 1, *(s + 1 for s in splits), 1)
    }
    ref = {t: run(built[e + 1], t) for t in batches}
    assert all(r.isfinite().all() and r.any() for r in ref.values())
    previous = get_offloader()
    try:
        for stage in (0, 1):  # in place; every step from a device copy
            for fast, layer in built.items():
                offloader = UVAOffloader(0, stage_min_tokens=stage)
                set_offloader(offloader)
                for t in batches:
                    assert torch.equal(run(layer, t), ref[t]), (stage, fast, t)
                    near = run(layer, t, "split").float() - ref[t].float()
                    assert near.norm() < 1e-2 * ref[t].float().norm(), (stage, fast, t)
                assert len(offloader.expert_stager._buffers) == 4 * stage
        set_offloader(None)

        split = built[splits[0] + 1]
        graph, (x, _, _) = torch.xpu.XPUGraph(), inputs[24]
        with torch.xpu.graph(graph):
            out = run(split, 24)
        for sign in (-1, 1):
            x.mul_(-1)
            graph.replay()
            assert torch.equal(out, run(built[e + 1], 24)), sign
        assert torch.equal(out, ref[24])

        # EPLB swaps a fast and a slow row, both routed, and the ids follow
        a, b = 1, 1 + (topk - 1) * (e // topk)
        assert a <= splits[0] < b
        for weight in split[1].eplb_expert_weights(split[0]):
            row = weight[a].clone()
            weight[a].copy_(weight[b])
            weight[b].copy_(row)
        for t in batches:
            ids = inputs[t][2]
            moved = torch.where(ids == a, b, torch.where(ids == b, a, ids))
            assert torch.equal(run(split, t, ids=moved.int()), ref[t]), t
        graph.replay()  # reads the rows where they are now
        assert not torch.equal(out, ref[24])

        # The control. int4 scales are 2 bytes each, so this reads twice the
        # bytes of a scale tensor: that must stay inside its pinned chunk.
        slow = built[1][2]._impls[1]
        slow.w13, slow.w2 = slow.w13.view(torch.int8), slow.w2.view(torch.int8)
        for scales in (slow.gemm1_wei_scales, slow.gemm2_wei_scales):
            start, end = scales.data_ptr(), scales.data_ptr() + 2 * scales.numel()
            assert any(
                c.data_ptr() <= start and end <= c.data_ptr() + c.numel()
                for c in xt._ARENA.chunks
            )
        for t in batches:
            assert not torch.equal(run(built[1], t), ref[t]), t
        torch.xpu.synchronize()
    finally:
        set_offloader(previous)
