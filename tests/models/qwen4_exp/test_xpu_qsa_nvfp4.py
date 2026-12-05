# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVFP4 main K/V on XPU: the attn2 read against a BF16 cache of the same values.

Every NVFP4 value (E2M1 times an E4M3 block scale) is exact in BF16, so attn2
over the packed rows must match attn2 over a BF16 cache holding their decode,
for the decode and prefill launches and at 8 and 4 query heads per KV head
(Qwen4-35B-A3B at TP=2 and TP=4). Needs an XPU card.
"""

import pytest
import torch

from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention
from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_cache
from vllm.platforms import current_platform
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="requires an XPU card"
)

HEAD_DIM, PAGE, BLOCKS, SELECTED = 256, 64, 48, 2048
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _decode_nvfp4(rows: torch.Tensor) -> torch.Tensor:
    """[..., HEAD_DIM // 2 + HEAD_DIM // 16] uint8 rows -> [..., HEAD_DIM] fp32."""
    rows = rows.cpu()
    data, scales = rows[..., : HEAD_DIM // 2], rows[..., HEAD_DIM // 2 :]
    nibbles = torch.stack((data & 0xF, data >> 4), dim=-1).flatten(-2).long()
    values = E2M1[nibbles & 7] * torch.where(nibbles & 8 != 0, -1.0, 1.0)
    scale = scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, dim=-1)
    return values * scale


@pytest.mark.parametrize("rows,prefill", [(8, False), (2304, True)])
@pytest.mark.parametrize("heads", [8, 4])
def test_attn2_nvfp4_matches_bf16_decode(rows: int, prefill: bool, heads: int):
    torch.manual_seed(0)
    dev = "xpu"
    full = nvfp4_kv_cache_full_dim(HEAD_DIM)
    num_slots = BLOCKS * PAGE
    # The runtime layout: one (block, slot, kv head) cell holds K | V rows.
    cache = torch.zeros(BLOCKS, PAGE, 1, 2 * full, dtype=torch.uint8, device=dev)
    k_cache, v_cache = cache.split(full, dim=-1)
    k_rows = torch.randn(num_slots, 1, HEAD_DIM, device=dev).to(torch.bfloat16) * 3
    v_rows = torch.randn(num_slots, 1, HEAD_DIM, device=dev).to(torch.bfloat16)
    slots = torch.arange(num_slots, dtype=torch.int64, device=dev)
    qsa_store_nvfp4_cache(k_cache, slots, k_rows)
    qsa_store_nvfp4_cache(v_cache, slots, v_rows)

    k_dec = _decode_nvfp4(k_cache)
    v_dec = _decode_nvfp4(v_cache)
    # The store is a 4-bit quantizer: close to its input, not equal.
    err = (k_dec - k_rows.float().cpu().view_as(k_dec)).abs().mean()
    assert err < 0.2 * k_rows.float().abs().mean().cpu(), err
    bf16 = torch.cat((k_dec, v_dec), dim=-1).to(torch.bfloat16).to(dev)
    k_bf16, v_bf16 = bf16.split(HEAD_DIM, dim=-1)

    q = torch.randn(rows, heads, HEAD_DIM, device=dev).to(torch.bfloat16)
    gate = torch.randn(rows, heads, HEAD_DIM, device=dev).to(torch.bfloat16)
    table = torch.randperm(BLOCKS, device=dev).to(torch.int32).view(1, BLOCKS)
    token_to_req = torch.zeros(rows, dtype=torch.int32, device=dev)
    indices = torch.full((rows, SELECTED + 1), -1, dtype=torch.int32, device=dev)
    for row in range(rows):
        count = SELECTED - (row % 7) * 100
        indices[row, :count] = torch.randperm(num_slots, device=dev)[:count].to(
            torch.int32
        )
        indices[row, SELECTED] = count

    def run(kc, vc, nvfp4):
        out = torch.empty_like(q)
        qsa_sparse_paged_attention(
            q, kc, vc, indices, table, token_to_req, prefill, out,
            output_gate=gate, kv_nvfp4=nvfp4,
        )
        return out.float()

    packed = run(k_cache, v_cache, True)
    reference = run(k_bf16, v_bf16, False)
    assert torch.isfinite(packed).all()
    torch.testing.assert_close(packed, reference, rtol=0, atol=0)
