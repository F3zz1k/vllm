# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`XPUExperts` builds its XpuFusedMoe once per layer and says so: one INFO
line per build, so the builds of a boot are a count in its log. Runs on CPU
with a stand-in for the kernel object."""

import itertools
from types import SimpleNamespace

import torch

import vllm.model_executor.layers.fused_moe.experts.xpu_moe as xpu_moe
from vllm.model_executor.layers.fused_moe.activation import MoEActivation


class _FakeImpl:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _experts(monkeypatch):
    lines: list[str] = []
    monkeypatch.setattr(xpu_moe, "XpuFusedMoe", _FakeImpl, raising=False)
    monkeypatch.setattr(xpu_moe, "_IMPL_BUILDS", itertools.count(1))
    monkeypatch.setattr(
        xpu_moe,
        "logger",
        SimpleNamespace(info=lambda msg, *args: lines.append(msg % args)),
    )
    experts = object.__new__(xpu_moe.XPUExperts)
    experts.quant_config = SimpleNamespace(  # type: ignore[assignment]
        weight_quant_dtype=None,
        w1_scale=None,
        w2_scale=None,
        w1_bias=None,
        w2_bias=None,
    )
    experts.moe_config = SimpleNamespace(  # type: ignore[assignment]
        num_local_experts=4,
        ep_rank=0,
        ep_size=1,
        experts_per_token=2,
        activation=MoEActivation.SILU,
    )
    experts.gemm1_clamp_limit = None
    experts.fused_moe_impl = None
    experts._weight_bindings = None
    experts._layer = None
    return experts, lines


def _layer(name: str):
    return SimpleNamespace(
        w13_weight=torch.zeros(4, 8, 2),
        w2_weight=torch.zeros(4, 2, 4),
        expert_map=None,
        layer_name=name,
    )


def test_one_line_per_layer_build_and_none_on_reuse(monkeypatch):
    experts, lines = _experts(monkeypatch)
    layer = _layer("model.layers.0.mlp.experts")
    experts.finalize_weight_storage(layer)  # type: ignore[arg-type]
    experts.finalize_weight_storage(layer)  # type: ignore[arg-type]
    # apply()'s path with the bound tensors: reused, not rebuilt
    experts.initialize_weights(
        layer.w13_weight, layer.w2_weight, 2, MoEActivation.SILU, None
    )
    want = (
        "XPU fused MoE built for model.layers.0.mlp.experts (first build): "
        "build 1 in this process, 4 local experts."
    )
    assert lines == [want]


def test_a_rebuild_on_new_weight_tensors_is_its_own_line(monkeypatch):
    experts, lines = _experts(monkeypatch)
    layer = _layer("model.layers.3.mlp.experts")
    experts.finalize_weight_storage(layer)  # type: ignore[arg-type]
    experts._layer = None
    experts.initialize_weights(
        torch.zeros(4, 8, 2), torch.zeros(4, 2, 4), 2, MoEActivation.SILU, None
    )
    assert len(lines) == 2
    assert "(rebuild, new weight tensors): build 2" in lines[1]
