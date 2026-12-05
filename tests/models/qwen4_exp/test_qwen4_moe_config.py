# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4-35B-A3B (``model_type="qwen4_moe"``) parses, registers and resolves.

The fixture under ``fixtures/qwen4-35b-a3b/config.json`` is the checkpoint's
own ``config.json`` (BF16 and FP8 ship the same one), committed so this test
never reaches the Hub. Everything here is CPU-only: it proves the config
surface and the registry wiring, not a model build.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.config import CacheConfig, ParallelConfig
from vllm.config.engram import EngramConfig, model_has_engram_layers
from vllm.config.speculative import SpeculativeConfig
from vllm.config.vllm import (
    DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES,
    VllmConfig,
    default_breakable_cudagraph_architectures,
)
from vllm.model_executor.models.config import (
    MODELS_CONFIG_MAP,
    Qwen4ExpForConditionalGenerationConfig,
)
from vllm.model_executor.models.registry import ModelRegistry
from vllm.transformers_utils.config import _CONFIG_REGISTRY, get_config
from vllm.transformers_utils.configs.qwen4_moe import (
    Qwen4MoeConfig,
    Qwen4MoeMTPConfig,
    Qwen4MoeTextConfig,
    Qwen4MoeVisionConfig,
)
from vllm.transformers_utils.model_arch_config_convertor import (
    MODEL_ARCH_CONFIG_CONVERTORS,
)

FIXTURE = Path(__file__).parent / "fixtures" / "qwen4-35b-a3b"
FP8_FIXTURE = Path(__file__).parent / "fixtures" / "qwen4-35b-a3b-fp8"
REAL_CONFIG = json.loads((FIXTURE / "config.json").read_text())
REAL_LAYER_TYPES = ["linear_attention"] * 40
for _qsa_layer in range(3, 40, 4):
    REAL_LAYER_TYPES[_qsa_layer] = "indexed_attention"

ARCH_TO_IMPL = {
    "Qwen4MoeForCausalLM": "Qwen4ExpForCausalLM",
    "Qwen4MoeForConditionalGeneration": "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeMTP": "Qwen4ExpMTP",
}


@pytest.fixture(scope="module")
def config() -> Qwen4MoeConfig:
    cfg = get_config(str(FIXTURE), trust_remote_code=False)
    assert isinstance(cfg, Qwen4MoeConfig)
    return cfg


def test_real_checkpoint_config_parses(config: Qwen4MoeConfig) -> None:
    """The checkpoint's config.json resolves to the vendored classes."""
    assert config.model_type == "qwen4_moe"
    assert config.architectures == ["Qwen4MoeForConditionalGeneration"]
    assert isinstance(config.text_config, Qwen4MoeTextConfig)
    assert isinstance(config.vision_config, Qwen4MoeVisionConfig)
    assert config.text_config.model_type == "qwen4_moe_text"
    assert config.vision_config.model_type == "qwen4_moe_vision"
    # The checkpoint ships `full_attention` on the QSA layers; the config must
    # rewrite exactly those to `indexed_attention`, or the layer builds dense
    # and its indexer tensors are dropped with only a warning.
    layer_types = config.text_config.layer_types
    assert [i for i, kind in enumerate(layer_types) if kind == "indexed_attention"] == [
        3,
        7,
        11,
        15,
        19,
        23,
        27,
        31,
        35,
        39,
    ]
    assert layer_types.count("linear_attention") == 30
    assert "full_attention" not in layer_types
    assert layer_types == REAL_LAYER_TYPES
    assert config.vision_config.out_hidden_size == 2048
    assert getattr(config, "quantization_config", None) is None


def test_fp8_variant_config_parses() -> None:
    """The FP8 release ships the same config plus a quantization block."""
    cfg = get_config(str(FP8_FIXTURE), trust_remote_code=False)
    assert isinstance(cfg, Qwen4MoeConfig)
    assert cfg.quantization_config["quant_method"] == "fp8"
    assert cfg.text_config.layer_types == REAL_LAYER_TYPES
    assert cfg.text_config.num_experts == 256
    assert cfg.text_config.ple_layer_ids == [2]


def test_derived_values_match_qwen4_35b_a3b(config: Qwen4MoeConfig) -> None:
    """Derived values the serving stack reads off the config."""
    text = config.text_config
    assert text.num_hidden_layers == 40
    assert text.vocab_size == 248320
    assert text.num_experts == 256
    assert text.num_experts_per_tok == 8
    assert text.hc_count == 4
    assert text.hc_lowrank == 256
    assert text.head_dim == 256
    # PLE: one head per (n-gram order, hash) pair, 8 bigrams + 8 trigrams.
    ngram_heads = (text.ngram_size - 1) * text.heads_per_ngram
    assert ngram_heads == 16
    assert text.ple_embed_dim == 2048
    assert text.ple_embed_dim // ngram_heads == 128
    assert text.ple_layer_ids == [2]
    assert text.split_ngram_parts == 128
    assert text.ngram_vocab_size_base == 10_000_000
    assert text.mtp_num_hidden_layers == 1


def test_layer_type_rewrite_is_idempotent() -> None:
    """A config that already reads `indexed_attention` is left alone."""
    text_fields = {
        k: v for k, v in REAL_CONFIG["text_config"].items() if k != "model_type"
    }
    text = Qwen4MoeTextConfig(**text_fields)
    again = Qwen4MoeTextConfig(**{**text_fields, "layer_types": text.layer_types})
    assert again.layer_types == text.layer_types
    assert again.number_of_conv_states == 3


@pytest.mark.parametrize(
    ("model_type", "config_cls"),
    [
        ("qwen4_moe", Qwen4MoeConfig),
        ("qwen4_moe_text", Qwen4MoeTextConfig),
        ("qwen4_moe_vision", Qwen4MoeVisionConfig),
        ("qwen4_moe_mtp", Qwen4MoeMTPConfig),
    ],
)
def test_model_type_is_registered(
    model_type: str, config_cls: type, tmp_path: Path
) -> None:
    """Every qwen4_moe model_type loads through vLLM's config loader."""
    assert _CONFIG_REGISTRY[model_type] is config_cls
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    loaded = get_config(str(tmp_path), trust_remote_code=False)
    assert type(loaded) is config_cls
    assert loaded.model_type == model_type


@pytest.mark.parametrize(("arch", "impl"), sorted(ARCH_TO_IMPL.items()))
def test_arch_is_registered_to_the_qwen4_exp_lane(arch: str, impl: str) -> None:
    """The served names are aliases of our Qwen4-Exp lane, not new code."""
    registered = ModelRegistry.models[arch]
    assert registered.module_name == "vllm.models.qwen4_exp"
    assert registered.class_name == impl


@pytest.mark.parametrize(("arch", "impl"), sorted(ARCH_TO_IMPL.items()))
def test_arch_loads_the_qwen4_exp_class(arch: str, impl: str) -> None:
    """The class the registry names exists and is the Qwen4-Exp one.

    Skipped where torchvision is absent: the Qwen4-Exp package imports the
    Qwen3-VL tower, which needs it, and the CPU test venv does not carry it.
    """
    pytest.importorskip("torchvision")
    model_cls = ModelRegistry.models[arch].load_model_cls()
    assert model_cls.__name__ == impl
    assert model_cls.__module__.startswith("vllm.models.qwen4_exp.")


def test_xpu_lane_defines_the_qwen4_moe_target_class() -> None:
    """XPU is where this model runs; that lane owns the class.

    Read from source rather than imported: the XPU module pulls in the
    Qwen3-VL tower, and the CPU test venv has no torchvision.
    """
    xpu_model = Path(__file__).parents[3] / "vllm/models/qwen4_exp/xpu/model.py"
    source = xpu_model.read_text()
    assert "class Qwen4ExpForConditionalGeneration(" in source
    assert "class Qwen4ExpForCausalLM(" in source


# The MTP draft is a projection of the target, not a PLE owner; Qwen4-Exp
# lists only its two served architectures here as well.
@pytest.mark.parametrize(
    "arch", ["Qwen4MoeForCausalLM", "Qwen4MoeForConditionalGeneration"]
)
def test_engram_layer_detection(arch: str, config: Qwen4MoeConfig) -> None:
    """PLE is the Engram placement choice, so the arch must be recognised."""
    model_config = SimpleNamespace(architecture=arch, hf_text_config=config.text_config)
    assert model_has_engram_layers(model_config)


def test_engram_layer_detection_off_without_ple(config: Qwen4MoeConfig) -> None:
    text_fields = {
        k: v for k, v in REAL_CONFIG["text_config"].items() if k != "model_type"
    }
    text = Qwen4MoeTextConfig(**{**text_fields, "ple_layer_ids": []})
    model_config = SimpleNamespace(
        architecture="Qwen4MoeForCausalLM", hf_text_config=text
    )
    assert not model_has_engram_layers(model_config)


def test_mtp_hf_config_override() -> None:
    """`method="mtp"` rewrites the qwen4_moe target onto its MTP draft."""
    target = Qwen4MoeConfig(
        **{k: v for k, v in REAL_CONFIG.items() if k != "transformers_version"}
    )
    draft = SpeculativeConfig.hf_config_override(target)
    assert draft.model_type == "qwen4_exp_mtp"
    assert draft.architectures == ["Qwen4ExpMTP"]
    assert draft.n_predict == 1
    assert draft.hc_mult == 4
    assert "qwen4_moe_mtp" in MODEL_ARCH_CONFIG_CONVERTORS


# ---------------------------------------------------------------------------
# The config/guard tables in `vllm/config/vllm.py` and the per-arch hooks in
# `vllm/model_executor/models/config.py` key on the *architecture string*, and
# the same lane answers to two of them: `qwen4_exp` (Flash-Next) and `qwen4_moe`
# (Qwen4-35B-A3B). A table that lists one and not the other is a silent gap.
# ---------------------------------------------------------------------------

EXP_MOE_ARCHS = [
    ("Qwen4ExpForCausalLM", "Qwen4MoeForCausalLM"),
    ("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"),
    ("Qwen4ExpMTP", "Qwen4MoeMTP"),
]


@pytest.mark.parametrize(("exp_arch", "moe_arch"), EXP_MOE_ARCHS)
def test_breakable_cudagraph_default_covers_qwen4_moe(
    exp_arch: str, moe_arch: str
) -> None:
    """A `qwen4_moe` body defaults to breakable CUDA graphs like its twin."""
    assert exp_arch in DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    assert moe_arch in DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    resolved = default_breakable_cudagraph_architectures()
    assert exp_arch in resolved
    assert moe_arch in resolved


def _engram_pool_config(
    arch: str,
    text_config,
    *,
    ubatching: bool = False,
    load_format: str = "auto",
    weight_transfer: bool = False,
) -> SimpleNamespace:
    """The slice of a ``VllmConfig`` `_resolve_and_verify_engram_config` reads."""
    return SimpleNamespace(
        model_config=SimpleNamespace(architecture=arch, hf_text_config=text_config),
        speculative_config=None,
        engram_config=EngramConfig(
            peer_group_size=2, peer_group_store="/tmp/qwen4-engram-pool"
        ),
        parallel_config=ParallelConfig(
            enable_dbo=ubatching, ubatch_size=2 if ubatching else 0
        ),
        load_config=SimpleNamespace(load_format=load_format),
        weight_transfer_config=object() if weight_transfer else None,
    )


@pytest.mark.parametrize(
    "refusal", ["dbo", "sharded-state", "weight-transfer"], ids=str
)
@pytest.mark.parametrize(("exp_arch", "moe_arch"), EXP_MOE_ARCHS[:2])
def test_engram_peer_group_guard_covers_qwen4_moe(
    exp_arch: str, moe_arch: str, refusal: str, config: Qwen4MoeConfig, monkeypatch
) -> None:
    """An Engram pool on a `qwen4_moe` body hits the same three refusals.

    A ``peer_group_size`` pool only exists on CUDA SM89+ (that gate is in
    ``EngramConfig.verify_parallel_config``), so the platform gates are
    satisfied here as a real pool body would satisfy them and the arch table
    under test is the one in ``vllm/config/vllm.py``.
    """
    monkeypatch.setattr("vllm.platforms.current_platform.is_cuda", lambda: True)
    monkeypatch.setattr(
        "vllm.platforms.current_platform.has_device_capability", lambda *_: True
    )
    options = {
        "dbo": {"ubatching": True},
        "sharded-state": {"load_format": "sharded_state"},
        "weight-transfer": {"weight_transfer": True},
    }[refusal]

    messages = []
    for arch in (exp_arch, moe_arch):
        with pytest.raises(ValueError) as excinfo:
            VllmConfig._resolve_and_verify_engram_config(
                _engram_pool_config(arch, config.text_config, **options)
            )
        messages.append(str(excinfo.value))
    assert messages[0] == messages[1]
    assert "Engram pool" in messages[0]


def _dflash_spec(
    *,
    hidden_size: int = 2048,
    vocab_size: int = 248320,
    block_size: int = 8,
    target_layer_ids: tuple[int, ...] = (3, 7, 11),
    num_speculative_tokens: int = 3,
) -> SimpleNamespace:
    """A DFlash2 drafter resolved against the Qwen4-35B-A3B text config."""
    draft = SimpleNamespace(
        architectures=["DFlash2DraftModel"],
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        dflash_config={
            "block_size": block_size,
            "target_layer_ids": list(target_layer_ids),
        },
    )
    return SimpleNamespace(
        method="dflash",
        draft_model_config=SimpleNamespace(hf_config=draft),
        num_speculative_tokens=num_speculative_tokens,
    )


def _dispatch_config(arch: str, text_config, spec: SimpleNamespace) -> SimpleNamespace:
    """The slice of a ``VllmConfig`` `try_verify_and_update_config` reads."""
    return SimpleNamespace(
        model_config=SimpleNamespace(
            architecture=arch,
            hf_text_config=text_config,
            config_updated=False,
            is_hybrid=False,
            convert_type="generate",
        ),
        speculative_config=spec,
        cache_config=CacheConfig(),
        parallel_config=ParallelConfig(),
        load_config=SimpleNamespace(load_format="auto"),
        weight_transfer_config=None,
        engram_config=None,
    )


DFLASH2_CASES = {
    "matching-drafter": (_dflash_spec(), True),
    "outside-xpu": (_dflash_spec(), False),
    "hidden-mismatch": (_dflash_spec(hidden_size=1024), True),
    "vocab-mismatch": (_dflash_spec(vocab_size=151936), True),
    "layer-out-of-range": (_dflash_spec(target_layer_ids=(99,)), True),
    "proposals-outside-block": (
        _dflash_spec(block_size=2, num_speculative_tokens=2),
        True,
    ),
}


@pytest.mark.parametrize(("exp_arch", "moe_arch"), EXP_MOE_ARCHS[:2])
def test_dflash2_verification_reaches_qwen4_moe(
    exp_arch: str, moe_arch: str, config: Qwen4MoeConfig
) -> None:
    """The per-arch dispatch runs the DFlash2 verifier for `qwen4_moe` too.

    ``VllmConfig.try_verify_and_update_config`` keys on
    ``model_config.architecture``, and that is the checkpoint's own name
    (``Qwen4MoeForConditionalGeneration``); without its own
    ``MODELS_CONFIG_MAP`` entry the DFlash2 rules would be skipped silently.
    """
    text_config = config.text_config
    assert (
        MODELS_CONFIG_MAP[moe_arch]
        is MODELS_CONFIG_MAP[exp_arch]
        is Qwen4ExpForConditionalGenerationConfig
    )

    outcomes: dict[tuple[str, str], str | None] = {}
    for arch in (exp_arch, moe_arch):
        for case, (spec, is_xpu) in DFLASH2_CASES.items():
            with patch("vllm.platforms.current_platform.is_xpu", return_value=is_xpu):
                try:
                    VllmConfig.try_verify_and_update_config(
                        _dispatch_config(arch, text_config, spec)
                    )
                except NotImplementedError as exc:
                    outcomes[arch, case] = str(exc)
                else:
                    outcomes[arch, case] = None

    for case in DFLASH2_CASES:
        assert outcomes[exp_arch, case] == outcomes[moe_arch, case], case
    assert outcomes[exp_arch, "matching-drafter"] is None
    assert "DFlash2" in (outcomes[exp_arch, "outside-xpu"] or "")
