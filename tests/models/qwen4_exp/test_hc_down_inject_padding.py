# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The HC down+inject merged GEMM's 16-row padding is not a checkpoint shard.

A Qwen4 block packs the HC low-rank down projection and the block injection into
one column-parallel GEMM whose row count is padded to 16 for alignment. The
checkpoint carries exactly two sources for it -- `input_mix_weight_down.weight`
and `block_inject_weight.weight` -- so the padding has to be `padding_size`, the
rows `MergedColumnParallelLinear` zeroes at construction, and never a third
output size. As an output size it becomes shard 2, which no checkpoint tensor
fills; the loader's stacked-linear guard then reports
`...input_mix_weight_down_block_inject.weight.2` as uninitialized, and
`default_loader.track_weights_loading` raises. That guard runs for unquantized
bodies only, so a BF16 body could not boot while every quantized Flash-Next body
loaded.
"""

from collections.abc import Iterable
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.model_executor import parameter
from vllm.model_executor.layers import linear
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.utils import AutoWeightsLoader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.qwen4_exp.xpu.hyperconnection import HyperConnection

try:  # the module pulls the qwen3_vl vision tower, which needs torchvision
    from vllm.models.qwen4_exp.xpu.model import Qwen4ExpModel

    _MODEL_IMPORT_ERROR = None
except Exception as exc:  # noqa: BLE001 - any import failure means "not here"
    Qwen4ExpModel = None
    _MODEL_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

HC, N_EMBD, LOWRANK = 4, 2048, 256
HC_DIM = HC * N_EMBD
PAD = (-(LOWRANK + HC)) % 16
ROWS = LOWRANK + HC
CONFIG = SimpleNamespace(
    hc_count=HC, hidden_size=N_EMBD, hc_lowrank=LOWRANK, rms_norm_eps=1e-6
)


@pytest.fixture(autouse=True)
def _no_tp(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (linear, parameter):
        monkeypatch.setattr(module, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(module, "get_tensor_model_parallel_rank", lambda: 0)


class _RecordingLinearMethod:
    """Stands in for a quantized linear method: records the shard sizes the
    layer hands `create_weights`, which is what the INT8 kernels size to."""

    def __init__(self) -> None:
        self.output_partition_sizes: list[int] | None = None

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype | None,
        weight_loader,
    ) -> None:
        self.output_partition_sizes = list(output_partition_sizes)
        weight = nn.Parameter(
            torch.zeros(sum(output_partition_sizes), input_size_per_partition)
        )
        set_weight_attrs(weight, {"output_dim": 0, "weight_loader": weight_loader})
        layer.register_parameter("weight", weight)


class _StubQuantConfig(QuantizationConfig):
    """A quantized config for the shard arithmetic only: no kernels."""

    def __init__(self, method: _RecordingLinearMethod) -> None:
        super().__init__()
        self._method = method

    def get_name(self) -> str:
        return "stub"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "_StubQuantConfig":
        raise NotImplementedError

    def get_quant_method(self, layer: nn.Module, prefix: str):
        return self._method


class _OneBlock(nn.Module):
    """One HC block under the attribute name the checkpoint uses."""

    def __init__(self) -> None:
        super().__init__()
        self.attn_hyper_connection = HyperConnection(CONFIG, prefix="attn")


def _merged(quant_config=None) -> linear.MergedColumnParallelLinear:
    return HyperConnection(
        CONFIG, prefix="hc", quant_config=quant_config
    ).input_mix_weight_down_block_inject


def test_bf16_body_has_two_shards_and_zeroed_padding() -> None:
    merged = _merged()
    assert merged.shard_ids == (0, 1)
    # The padding stays in the row count (alignment), out of the shard set.
    assert merged.output_sizes == [LOWRANK, HC, PAD]
    assert merged.weight.shape == (ROWS + PAD, HC_DIM) == (272, HC_DIM)
    assert torch.count_nonzero(merged.weight[ROWS:]) == 0
    # The shard no checkpoint can fill is gone from the guard's input.
    assert merged.pop_missing_shards() == []


def test_quantized_body_keeps_the_padded_row_count_and_two_shards() -> None:
    method = _RecordingLinearMethod()
    merged = _merged(_StubQuantConfig(method))
    assert merged.shard_ids == (0, 1)
    assert merged.output_sizes == [LOWRANK, HC, PAD]
    # What the INT8 kernels size against: 272 rows, no third shard.
    assert method.output_partition_sizes == [LOWRANK, HC, PAD]
    assert merged.weight.shape[0] == sum(method.output_partition_sizes) == 272


def _rand(rows: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(rows, HC_DIM, generator=generator)


def test_the_two_checkpoint_tensors_fill_the_merged_layer() -> None:
    """The load the BF16 boot failed on, over one HC pair.

    Drives the merged layer's own loader with the two checkpoint tensors at the
    shard ids `Qwen4ExpModel.hf_to_vllm_mapper` gives them (down 0, inject 1),
    then runs `default_loader.track_weights_loading` -- the guard that raised.
    Does not walk checkpoint files or build the model.
    """
    block = _OneBlock()
    merged = block.attn_hyper_connection.input_mix_weight_down_block_inject
    merged.weight.data.fill_(float("nan"))  # an unfilled slot would stay NaN
    down, inject = _rand(LOWRANK, 0), _rand(HC, 1)

    merged.weight_loader(merged.weight, down, 0)
    merged.weight_loader(merged.weight, inject, 1)
    hc = block.attn_hyper_connection
    hc.hc_norm.weight.data.copy_(torch.randn(HC_DIM))
    hc.input_mix_weight_up.weight.data.copy_(torch.randn(HC_DIM, LOWRANK))

    # Unbound: the method reads no instance state.
    DefaultModelLoader.track_weights_loading(
        None,
        block,
        {
            f"attn_hyper_connection.{name}.weight"
            for name in (
                "hc_norm",
                "input_mix_weight_up",
                "input_mix_weight_down_block_inject",
            )
        },
    )

    assert merged.pop_missing_shards() == []
    assert torch.equal(merged.weight[:LOWRANK], down)
    assert torch.equal(merged.weight[LOWRANK:ROWS], inject)
    assert torch.count_nonzero(merged.weight[ROWS:]) == 0
    assert not torch.isnan(merged.weight).any()


@pytest.mark.skipif(
    Qwen4ExpModel is None,
    reason=f"qwen4 model module not importable here: {_MODEL_IMPORT_ERROR}",
)
def test_the_mapper_sends_the_checkpoint_tensors_to_shards_zero_and_one() -> None:
    """The whole mapping path: the checkpoint's HC names, the mapper, the guard."""
    generator = torch.Generator().manual_seed(2)
    checkpoint: Iterable[tuple[str, torch.Tensor]] = (
        (
            "attn_hyper_connection.hc_norm.weight",
            torch.randn(HC_DIM, generator=generator),
        ),
        ("attn_hyper_connection.input_mix_weight_down.weight", _rand(LOWRANK, 3)),
        ("attn_hyper_connection.block_inject_weight.weight", _rand(HC, 4)),
        (
            "attn_hyper_connection.input_mix_weight_up.weight",
            torch.randn(HC_DIM, LOWRANK, generator=generator),
        ),
    )
    block = _OneBlock()
    loaded = AutoWeightsLoader(block).load_weights(
        checkpoint, mapper=Qwen4ExpModel.hf_to_vllm_mapper
    )
    DefaultModelLoader.track_weights_loading(None, block, loaded)
    assert not [name for name in loaded if name.endswith(".2")]
