# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU Qwen3.5 model and host towers: a host-tower copy holds the vision
tower alone, as the torch.compile model's copy does."""

from types import SimpleNamespace

import pytest
from torch import nn

import vllm.model_executor.models.qwen3_5 as compile_model
import vllm.models.qwen3_5.xpu.model as xpu_model
from vllm.config.multimodal import MultiModalConfig
from vllm.distributed.parallel_state import single_rank_model_parallel
from vllm.model_executor.models.utils import StageMissingLayer

pytestmark = pytest.mark.cpu_test

DIM = 4


@pytest.mark.parametrize(
    "name", ["Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration"]
)
def test_host_tower_opt_in_matches_the_compile_model(name):
    # `build_host_tower_module` reads the class's own flag, not an inherited one.
    def opted_in(cls):
        return vars(cls).get("supports_host_tower", False)

    assert opted_in(getattr(xpu_model, name)) == opted_in(getattr(compile_model, name))


class _LanguageModel(nn.Module):
    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__()
        self.proj = nn.Linear(DIM, DIM)
        self.make_empty_intermediate_tensors = None


@pytest.fixture
def stub_parts(monkeypatch):
    monkeypatch.setattr(
        xpu_model,
        "Qwen3_VisionTransformer",
        lambda *args, **kwargs: nn.Linear(DIM, DIM),
    )
    monkeypatch.setattr(xpu_model, "build_mm_input_norm", lambda _: None)
    monkeypatch.setattr(xpu_model, "cached_tokenizer_from_config", lambda _: None)
    monkeypatch.setattr(xpu_model, "Qwen3_5ForCausalLM", _LanguageModel)

    def no_decode_setup(_):
        raise AssertionError("specialized decode set up on a host-tower copy")

    monkeypatch.setattr(xpu_model, "initialize_specialized_decode", no_decode_setup)


def _build(**mm_kwargs):
    mm_config = MultiModalConfig(**mm_kwargs)
    hf_config = SimpleNamespace(
        vision_config=SimpleNamespace(out_hidden_size=DIM), rms_norm_eps=1e-6
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        multimodal_config=mm_config,
        get_multimodal_config=lambda: mm_config,
    )
    vllm_config = SimpleNamespace(model_config=model_config, quant_config=None)
    with single_rank_model_parallel():
        return xpu_model.Qwen3_5ForConditionalGeneration(vllm_config=vllm_config)


def test_host_copy_holds_the_vision_tower_and_nothing_else(stub_parts):
    model = _build(
        mm_encoder_host_towers={"vision_tower": 2}, mm_encoder_host_twin="vision_tower"
    )

    assert isinstance(model.visual, nn.Linear)
    assert isinstance(model.language_model, StageMissingLayer)
    assert model._language_model_names == ["language_model"]
    assert {name for name, _ in model.named_parameters()} == {
        "visual.weight",
        "visual.bias",
    }
    # Loading the copy's weights runs the model's own post-load hook.
    model.process_weights_after_loading()


def test_workers_build_the_language_model_without_the_host_tower(stub_parts):
    model = _build(mm_encoder_host_towers={"vision_tower": 2})

    assert isinstance(model.visual, StageMissingLayer)
    assert isinstance(model.language_model, _LanguageModel)
    assert model._tower_modalities == {"vision_tower": {"image", "video"}}
