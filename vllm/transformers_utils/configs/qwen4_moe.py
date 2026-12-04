# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native configs for Qwen4 MoE (``model_type="qwen4_moe"``).

The production ``Qwen/Qwen4-35B-A3B`` checkpoint is a rescaling of the same
architecture family as Qwen4-Exp: a GatedDeltaNet + QSA hybrid stack with
hyper-connections and a PLE n-gram table. What changes between the two is the
``model_type`` strings and the dims, so the classes here subclass the
Transformers ``qwen4_exp`` configs and only rename the model types:

- ``qwen4_moe`` / ``Qwen4MoeConfig`` — the multimodal top level
- ``qwen4_moe_text`` / ``Qwen4MoeTextConfig`` — the language tower
- ``qwen4_moe_vision`` / ``Qwen4MoeVisionConfig`` — the Qwen3-VL-shaped tower
- ``qwen4_moe_mtp`` / ``Qwen4MoeMTPConfig`` — the text tower viewed as an MTP
  draft, the shape ``SpeculativeConfig`` builds for ``method="mtp"``

Transformers in the serving env ships ``qwen4_exp`` and no ``qwen4_moe``, so
the names are registered in-tree (``vllm.transformers_utils.config``) instead
of bumping Transformers. Subclassing keeps the field set, the ``@strict``
validation and the tensor-parallel plans in lock-step with upstream: a
checkpoint resolves to the same values through either class.

Defaults are the Qwen4-35B-A3B checkpoint's where they differ from Qwen4-Exp;
a checkpoint config.json always overrides them.
"""

from transformers.models.qwen4_exp import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
    Qwen4ExpVisionConfig,
)


class Qwen4MoeTextConfig(Qwen4ExpTextConfig):
    """Language tower of Qwen4-35B-A3B (``model_type="qwen4_moe_text"``)."""

    model_type = "qwen4_moe_text"

    # Qwen4-35B-A3B rescales Qwen4-Exp; these are the checkpoint's values.
    max_position_embeddings: int = 1_048_576
    num_experts: int = 256
    num_experts_per_tok: int = 8
    hc_lowrank: int = 256
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    split_ngram_parts: int = 128

    def __post_init__(self, **kwargs):
        super().__post_init__(**kwargs)
        # The checkpoint ships "full_attention" on the layers that actually
        # run QSA; "indexed_attention" is what the Qwen4-Exp model code builds
        # QSA for. Upstream's Qwen4ExpTextConfig does this rewrite too; it is
        # repeated here because getting it wrong is silent: the layer builds
        # dense and every `self_attn.indexer.*` tensor is dropped with only a
        # warning. The transform is idempotent.
        if "full_attention" in self.layer_types:
            self.layer_types = [
                "indexed_attention" if layer == "full_attention" else layer
                for layer in self.layer_types
            ]


class Qwen4MoeVisionConfig(Qwen4ExpVisionConfig):
    """Vision tower of Qwen4-35B-A3B (``model_type="qwen4_moe_vision"``)."""

    model_type = "qwen4_moe_vision"

    out_hidden_size: int = 2048


class Qwen4MoeConfig(Qwen4ExpConfig):
    """Top-level Qwen4-35B-A3B config (``model_type="qwen4_moe"``)."""

    model_type = "qwen4_moe"
    sub_configs_defaults = {
        "vision_config": Qwen4MoeVisionConfig,
        "text_config": Qwen4MoeTextConfig,
    }


class Qwen4MoeMTPConfig(Qwen4MoeTextConfig):
    """Qwen4-35B-A3B language tower as an MTP draft.

    ``SpeculativeConfig`` rewrites ``qwen4_moe`` / ``qwen4_moe_text`` to this
    model type in memory; the registration also covers a checkpoint saved with
    it. MTP depth is read from ``mtp_num_hidden_layers`` (falling
    back to ``num_nextn_predict_layers``), exactly as for Qwen4-Exp.
    """

    model_type = "qwen4_moe_mtp"


__all__ = [
    "Qwen4MoeConfig",
    "Qwen4MoeTextConfig",
    "Qwen4MoeVisionConfig",
    "Qwen4MoeMTPConfig",
]
