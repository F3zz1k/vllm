# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import enum
import functools
import inspect
import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast

import torch

import vllm.envs as envs
import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.distributed.eplb.expert_weights import ExpertWeight
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import xpu_eddy
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.model_executor.layers.fused_moe.experts.lora_experts_mixin import (
    LoRAExpertsMixin,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)
from vllm.model_executor.layers.fused_moe.xpu_expert_tiers import (
    ExpertTiers,
    remap_unrouted,
)
from vllm.model_executor.layers.quantization.utils import entry_rows
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTensorSym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kInt4Static,
    kInt4Static32,
    kInt8DynamicTokenSym,
    kMxfp4Dynamic,
    kMxfp4Static,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.utils import is_weights_pre_processed
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts

if current_platform.is_xpu():
    from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe


_STAGED_FIELDS = ("w13", "w2", "gemm1_wei_scales", "gemm2_wei_scales")

# XpuFusedMoe objects built in this process (`XPUExperts._build_impl`): one
# per MoE layer at load, one more per rebuild.
_IMPL_BUILDS = itertools.count(1)


@triton.jit
def _tanh_clamp_kernel(x_ptr, n, limit, inv_limit, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    z = tl.load(x_ptr + offs, mask=mask).to(tl.float32) * inv_limit
    # tanh(z) = 1 - 2 / (exp(2z) + 1): exact limits at +-inf, fp32 error far below the bf16 store.
    t = 1.0 - 2.0 / (tl.exp(2.0 * z) + 1.0)
    tl.store(x_ptr + offs, (limit * t).to(x_ptr.dtype.element_ty), mask=mask)


def tanh_clamp_(x: torch.Tensor, limit: float) -> None:
    """In place x = limit * tanh(x / limit), computed in fp32 and stored in x's dtype: the clamp of
    CLAMPED_RELU2_NO_MUL in one read and one write (the unfused torch ops cost ~12x more on large batches)."""
    assert x.is_contiguous()
    n = x.numel()
    if n == 0:
        return
    block = 4096
    _tanh_clamp_kernel[(triton.cdiv(n, block),)](x, n, float(limit), 1.0 / float(limit), BLOCK=block)


def _kernel_activation(activation: MoEActivation) -> MoEActivation:
    """The activation the XPU fused MoE kernel runs: CLAMPED_RELU2_NO_MUL runs as RELU2_NO_MUL with its tanh clamp
    applied in the activation hook (`XPUExperts._relu2_clamp_hooks`)."""
    if activation == MoEActivation.CLAMPED_RELU2_NO_MUL:
        return MoEActivation.RELU2_NO_MUL
    return activation


def staged_impl(impl: "XpuFusedMoe", num_tokens: int, slot: str) -> "XpuFusedMoe":
    """``impl``, or a shallow copy that reads its UVA-offloaded weights and
    scales from the offloader's staging buffers for this step
    (``--cpu-offload-stage-min-tokens``). XpuFusedMoe holds its own weight
    tensors, so the experts stage them here instead of through the w1/w2
    arguments of the modular kernel."""
    from vllm.model_executor.offloader.base import get_offloader

    offloader = get_offloader()
    staged: dict[str, torch.Tensor] = {}
    for field in _STAGED_FIELDS:
        tensor = getattr(impl, field, None)
        if tensor is None:
            continue
        copy_ = offloader.maybe_stage(tensor, num_tokens, f"{slot}.{field}")
        if copy_ is not tensor:
            staged[field] = copy_
    if not staged:
        return impl
    impl = copy.copy(impl)
    for field, tensor in staged.items():
        setattr(impl, field, tensor)
    return impl


_COPY_WORDS = 2048  # 8-byte words per work-item group of _copy_rows_kernel


@triton.jit(do_not_specialize=["num_global"])
def _flag_rows_kernel(ids_ptr, map_ptr, flags_ptr, num_global):
    e = tl.load(ids_ptr + tl.program_id(0))
    if (e >= 0) & (e < num_global):
        r = tl.load(map_ptr + e)
        if r >= 0:
            tl.store(flags_ptr + r, 1)


@triton.jit(do_not_specialize=["words"])
def _copy_rows_kernel(dst_ptr, src_ptr, flags_ptr, words, BLOCK: tl.constexpr):
    r = tl.program_id(0)
    if tl.load(flags_ptr + r) == 0:
        return
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < words
    at = r.to(tl.int64) * words + offs
    tl.store(dst_ptr + at, tl.load(src_ptr + at, mask=m, other=0), mask=m)


def copy_in_impl(
    impl: "XpuFusedMoe", topk_ids: torch.Tensor, slot: str
) -> "XpuFusedMoe":
    """``impl`` reading the host rows ``topk_ids`` routes to from the staging
    buffers, which this call fills (VLLM_XPU_EXPERT_COPY_IN). A copy kernel
    keeps more reads in flight over the bus than the grouped GEMM does in
    place. Its launches do not depend on the routing, so a graph captures them;
    the layers share the buffers in stream order, as in ``staged_impl``."""
    from vllm.model_executor.offloader.base import get_offloader

    offloader = get_offloader()
    pairs = []
    for field in _STAGED_FIELDS:
        src = getattr(impl, field, None)
        if src is None:
            continue
        dst = offloader.stage_buffer(src, f"{slot}.{field}")
        if dst is None:
            return impl
        pairs.append((field, dst, src))
    ids = topk_ids.contiguous()
    rows = pairs[0][2].shape[0]
    flags = torch.zeros(rows, dtype=torch.int32, device=ids.device)
    _flag_rows_kernel[(ids.numel(),)](
        ids, impl.expert_map, flags, impl.expert_map.shape[0]
    )
    impl = copy.copy(impl)
    for field, dst, src in pairs:
        to, frm = (t.view(torch.uint8).view(rows, -1).view(torch.int64) for t in (dst, src))
        words = frm.shape[1]
        _copy_rows_kernel[(rows, triton.cdiv(words, _COPY_WORDS))](
            to, frm, flags, words, BLOCK=_COPY_WORDS
        )
        setattr(impl, field, dst)
    return impl


# n_ids is not specialised: one compiled variant serves every batch size.
@triton.jit(do_not_specialize=["n_ids"])
def _sentinel_ids_kernel(
    ids_ptr, out_ptr, n_ids, sentinel, counts_ptr, n_experts, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_ids
    x = tl.load(ids_ptr + offs, mask=m, other=0)
    tl.store(out_ptr + offs, tl.where(x < 0, sentinel, x).to(x.dtype), mask=m)
    tl.store(
        counts_ptr + offs, tl.zeros([BLOCK], dtype=tl.int32), mask=offs < n_experts
    )


def sentinel_ids_and_counts(
    topk_ids: torch.Tensor, sentinel: int, num_local_experts: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``where(topk_ids < 0, sentinel, topk_ids)`` and a zeroed int32
    ``rows_per_expert`` for the fused MoE to fill, in one launch."""
    ids = topk_ids.contiguous()
    out = torch.empty_like(ids)
    counts = torch.empty((num_local_experts,), dtype=torch.int32, device=ids.device)
    block = 256
    grid = (max(triton.cdiv(max(ids.numel(), num_local_experts), block), 1),)
    _sentinel_ids_kernel[grid](
        ids,
        out,
        ids.numel(),
        sentinel,
        counts,
        num_local_experts,
        BLOCK=block,
        num_warps=1,
    )
    return out.view(topk_ids.shape), counts


@triton.jit(do_not_specialize=["hidden"])
def _pick_rows_kernel(
    y_ptr,
    a_ptr,
    a_rows_ptr,
    b_ptr,
    b_rows_ptr,
    c_ptr,
    c_rows_ptr,
    hidden,
    HAS_B: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_C: tl.constexpr,
    d_ptr=None,
    d_rows_ptr=None,
    HAS_D: tl.constexpr = False,
):
    """y[i] = a[a_rows[i]] if a_rows[i] >= 0, else b[b_rows[i]] if
    b_rows[i] >= 0, else c[c_rows[i]] if c_rows[i] >= 0, else d[d_rows[i]]
    if d_rows[i] >= 0 (HAS_C, HAS_D: the CPU tier's rows, staged to the card
    or computed on the CPU), else zeros; i runs over the (token, top-k)
    pairs."""
    i = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < hidden
    # The row numbers as vectors, so every mask is a full vector.
    ra = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(a_rows_ptr + i)
    in_a = ra >= 0
    free = ra < 0
    v = tl.load(
        a_ptr + tl.maximum(ra, 0).to(tl.int64) * hidden + offs,
        mask=m & in_a,
        other=0.0,
    )
    if HAS_B:
        rb = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(b_rows_ptr + i)
        vb = tl.load(
            b_ptr + tl.maximum(rb, 0).to(tl.int64) * hidden + offs,
            mask=m & (rb >= 0) & (ra < 0),
            other=0.0,
        )
        v = tl.where(in_a, v, vb)
        free = free & (rb < 0)
    if HAS_C:
        rc = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(c_rows_ptr + i)
        vc = tl.load(
            c_ptr + tl.maximum(rc, 0).to(tl.int64) * hidden + offs,
            mask=m & (rc >= 0) & free,
            other=0.0,
        )
        v = tl.where(free, vc, v)
        if HAS_D:
            free = free & (rc < 0)
            rd = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(d_rows_ptr + i)
            vd = tl.load(
                d_ptr + tl.maximum(rd, 0).to(tl.int64) * hidden + offs,
                mask=m & (rd >= 0) & free,
                other=0.0,
            )
            v = tl.where(free, vd, v)
    tl.store(y_ptr + i.to(tl.int64) * hidden + offs, v, mask=m)


@triton.jit(do_not_specialize=["hidden"])
def _sum_topk_kernel(
    out_ptr,
    w_ptr,
    a_ptr,
    a_rows_ptr,
    b_ptr,
    b_rows_ptr,
    c_ptr,
    c_rows_ptr,
    hidden,
    TOPK: tl.constexpr,
    DIRECT: tl.constexpr,
    HAS_B: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_C: tl.constexpr,
    d_ptr=None,
    d_rows_ptr=None,
    HAS_D: tl.constexpr = False,
):
    """out[t] = sum over k = 0 .. TOPK-1, in that order, of w[t, k] times the
    row of (t, k): row t*TOPK+k of a (DIRECT), or a[a_rows] / b[b_rows] /
    c[c_rows] / d[d_rows] as in _pick_rows_kernel. fp32 accumulation, one store in out's
    dtype. A pair no source holds adds an exact zero, so the order of the
    others, and the result, do not depend on which source held which pair."""
    t = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    m = offs < hidden
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        i = t * TOPK + k
        wk = tl.load(w_ptr + i).to(tl.float32)
        if DIRECT:
            v = tl.load(a_ptr + i.to(tl.int64) * hidden + offs, mask=m, other=0.0)
        else:
            ra = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(a_rows_ptr + i)
            in_a = ra >= 0
            free = ra < 0
            v = tl.load(
                a_ptr + tl.maximum(ra, 0).to(tl.int64) * hidden + offs,
                mask=m & in_a,
                other=0.0,
            )
            if HAS_B:
                rb = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(b_rows_ptr + i)
                vb = tl.load(
                    b_ptr + tl.maximum(rb, 0).to(tl.int64) * hidden + offs,
                    mask=m & (rb >= 0) & (ra < 0),
                    other=0.0,
                )
                v = tl.where(in_a, v, vb)
                free = free & (rb < 0)
            if HAS_C:
                rc = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(c_rows_ptr + i)
                vc = tl.load(
                    c_ptr + tl.maximum(rc, 0).to(tl.int64) * hidden + offs,
                    mask=m & (rc >= 0) & free,
                    other=0.0,
                )
                v = tl.where(free, vc, v)
                if HAS_D:
                    free = free & (rc < 0)
                    rd = tl.zeros([BLOCK], dtype=tl.int32) + tl.load(d_rows_ptr + i)
                    vd = tl.load(
                        d_ptr + tl.maximum(rd, 0).to(tl.int64) * hidden + offs,
                        mask=m & (rd >= 0) & free,
                        other=0.0,
                    )
                    v = tl.where(free, vd, v)
        acc += v.to(tl.float32) * wk
    tl.store(
        out_ptr + t.to(tl.int64) * hidden + offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=m,
    )


_COMBINE_BLOCK = 1024
# Tokens per exchange in "exact" mode: bounds the per-(token, top-k) buffer
# to EXACT_CHUNK x top_k x hidden values.
EXACT_CHUNK = 512


def sum_topk(
    out: torch.Tensor,
    topk_weights: torch.Tensor,
    sources: list[tuple[torch.Tensor, torch.Tensor]],
) -> None:
    """``out[t] = sum_k topk_weights[t, k] * row(t, k)`` in k order, fp32
    accumulation, one rounding to ``out``'s dtype. ``sources`` are one to
    four ``(rows, row_map)``: the expert-grouped outputs of a fused-MoE call
    and its ``[tokens, top_k]`` map (-1: not computed there), or the rows the
    CPU computed and theirs; a pair is taken from the first source that
    holds it. The sum is the same bits whichever source held which pair."""
    num_tokens, top_k = topk_weights.shape
    if num_tokens == 0:
        return
    hidden = out.shape[-1]
    (a, a_rows), (b, b_rows), (c, c_rows), (d, d_rows) = _four(sources)
    grid = (num_tokens, triton.cdiv(hidden, _COMBINE_BLOCK))
    _sum_topk_kernel[grid](
        out,
        topk_weights.contiguous(),
        a,
        a_rows.contiguous(),
        b,
        b_rows.contiguous(),
        c,
        c_rows.contiguous(),
        hidden,
        TOPK=top_k,
        DIRECT=False,
        HAS_B=len(sources) > 1,
        BLOCK=_COMBINE_BLOCK,
        HAS_C=len(sources) > 2,
        d_ptr=d,
        d_rows_ptr=d_rows.contiguous(),
        HAS_D=len(sources) > 3,
    )


def _four(
    sources: list[tuple[torch.Tensor, torch.Tensor]],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """``sources`` padded to four with the first (unread: HAS_B / HAS_C /
    HAS_D)."""
    assert 1 <= len(sources) <= 4, "one to four sources"
    return list(sources) + [sources[0]] * (4 - len(sources))


def sum_topk_direct(
    out: torch.Tensor, topk_weights: torch.Tensor, per_k: torch.Tensor
) -> None:
    """``sum_topk`` over a dense ``[tokens * top_k, hidden]`` buffer."""
    num_tokens, top_k = topk_weights.shape
    if num_tokens == 0:
        return
    hidden = out.shape[-1]
    grid = (num_tokens, triton.cdiv(hidden, _COMBINE_BLOCK))
    _sum_topk_kernel[grid](
        out,
        topk_weights.contiguous(),
        per_k,
        per_k,
        per_k,
        per_k,
        per_k,
        per_k,
        hidden,
        TOPK=top_k,
        DIRECT=True,
        HAS_B=False,
        BLOCK=_COMBINE_BLOCK,
        HAS_C=False,
        d_ptr=per_k,
        d_rows_ptr=per_k,
        HAS_D=False,
    )


def pick_rows(
    per_k: torch.Tensor, sources: list[tuple[torch.Tensor, torch.Tensor]]
) -> None:
    """``per_k[i]`` = the row of pair ``i`` from the first source holding it,
    zeros where none does (see ``sum_topk``)."""
    if per_k.shape[0] == 0:
        return
    hidden = per_k.shape[-1]
    (a, a_rows), (b, b_rows), (c, c_rows), (d, d_rows) = _four(sources)
    grid = (per_k.shape[0], triton.cdiv(hidden, _COMBINE_BLOCK))
    _pick_rows_kernel[grid](
        per_k,
        a,
        a_rows.contiguous().view(-1),
        b,
        b_rows.contiguous().view(-1),
        c,
        c_rows.contiguous().view(-1),
        hidden,
        HAS_B=len(sources) > 1,
        BLOCK=_COMBINE_BLOCK,
        HAS_C=len(sources) > 2,
        d_ptr=d,
        d_rows_ptr=d_rows.contiguous().view(-1),
        HAS_D=len(sources) > 3,
    )


def combine_exact(
    output: torch.Tensor,
    topk_weights: torch.Tensor,
    sources: list[tuple[torch.Tensor, torch.Tensor]],
    ep_rank: int,
    all_reduce: Any,
    chunk: int = EXACT_CHUNK,
) -> None:
    """The routed sum independent of where each expert was computed.

    Every (token, top-k) pair is computed by exactly one expert-parallel rank
    (one tier of it): each rank writes the pairs it holds into a dense
    ``[tokens * top_k, hidden]`` buffer, zeros elsewhere, and the all-reduce
    adds them; with one nonzero term per element that sum is exact. Each
    rank then has every pair, and rank 0 sums them in k order (``sum_topk``);
    the other ranks output zeros, so the layer's usual all-reduce of the
    ranks' outputs adds this sum to nothing. Done in chunks of ``chunk``
    tokens to bound the buffer."""
    num_tokens, top_k = topk_weights.shape
    hidden = output.shape[-1]
    if ep_rank != 0:
        output.zero_()
    for start in range(0, num_tokens, chunk):
        end = min(start + chunk, num_tokens)
        per_k = torch.empty(
            ((end - start) * top_k, hidden),
            dtype=sources[0][0].dtype,
            device=output.device,
        )
        pick_rows(per_k, [(rows, rmap[start:end]) for rows, rmap in sources])
        per_k = all_reduce(per_k)
        if ep_rank == 0:
            sum_topk_direct(output[start:end], topk_weights[start:end], per_k)


class _Captured:
    """The expert-grouped outputs of one fused-MoE call, from its
    ``output_hook``: (gemm2 output, row map)."""

    def __init__(self) -> None:
        self.rows: torch.Tensor | None = None
        self.row_map: torch.Tensor | None = None

    def __call__(
        self, gemm2_output: torch.Tensor, act: torch.Tensor, row_map: torch.Tensor
    ) -> None:
        self.rows, self.row_map = gemm2_output, row_map

    def source(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.rows is not None and self.row_map is not None, (
            "the fused MoE did not call its output_hook"
        )
        return self.rows, self.row_map


@functools.cache
def fused_moe_has_output_hook() -> bool:
    return "output_hook" in inspect.signature(XpuFusedMoe.apply).parameters


class PlacementTrace:
    """Debug: where each routed expert of every token was computed.

    Set ``VLLM_XPU_MOE_PLACEMENT_TRACE=<prefix>`` and create ``<prefix>.on``
    while the request of interest runs alone; each rank appends one JSON line
    per MoE layer call to ``<prefix>.rank<R>.jsonl``: the layer, the call
    number, and per token and top-k the physical expert id, the router
    weight, and on this rank ``F<row>`` (device tier), ``S<row>`` (host
    tier), ``C`` (computed on this rank's CPU, --cpu-offload-pinned-gb) or
    ``-`` (another rank), plus the logical expert where this rank
    knows it (expert store on). Graph replays run no Python, so only eager
    steps are traced (boot with --enforce-eager for a full trace)."""

    MAX_LINES = 200_000

    def __init__(self, prefix: str, ep_rank: int):
        self.prefix = prefix
        self.path = f"{prefix}.rank{ep_rank}.jsonl"
        self.ep_rank = ep_rank
        self.calls: dict[str, int] = {}
        self.lines = 0

    def active(self) -> bool:
        import os

        accelerator = torch.accelerator
        capturing = (
            accelerator.is_available() and accelerator.current_stream().is_capturing()
        )
        return (
            self.lines < self.MAX_LINES
            and not capturing
            and os.path.exists(self.prefix + ".on")
        )

    def record(
        self,
        tiers: "ExpertTiers",
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ) -> None:
        import json

        from vllm.utils.gpu_sync_debug import gpu_sync_allowed

        name = tiers.layer_name
        call = self.calls.get(name, 0)
        self.calls[name] = call + 1
        assert tiers.fast_map is not None and tiers.slow_map is not None
        with gpu_sync_allowed():
            ids = topk_ids.long().cpu()
            weights = topk_weights.float().cpu()
            fast_map = tiers.fast_map.cpu()
            slow_map = tiers.slow_map.cpu()
        valid = (ids >= 0) & (ids < tiers.num_global)
        safe = torch.where(valid, ids, torch.zeros_like(ids))
        fast_row = torch.where(valid, fast_map[safe].long(), -1)
        slow_row = torch.where(valid, slow_map[safe].long(), -1)
        logical = tiers.slot_logical
        # This rank's tier per physical id when slots are computed on the CPU
        # (neither map holds those: they would read as another rank's).
        cpu_tier = (
            getattr(tiers, "_tier_of_global", None)
            if getattr(tiers, "cpu", None) is not None
            else None
        )
        where: list[list[str]] = []
        experts: list[list[int]] = []
        for t in range(ids.shape[0]):
            row_where, row_logical = [], []
            for k in range(ids.shape[1]):
                g = int(ids[t, k])
                if fast_row[t, k] >= 0:
                    row_where.append(f"F{int(fast_row[t, k])}")
                elif slow_row[t, k] >= 0:
                    row_where.append(f"S{int(slow_row[t, k])}")
                elif (
                    cpu_tier is not None
                    and 0 <= g < len(cpu_tier)
                    and (
                        int(cpu_tier[g]) == 2  # expert_tier_map.HOST
                    )
                ):
                    row_where.append("C")
                else:
                    row_where.append("-")
                slot = tiers.local_of.get(g, -1) if logical is not None else -1
                row_logical.append(int(logical[slot]) if slot >= 0 else -1)
            where.append(row_where)
            experts.append(row_logical)
        entry = {
            "layer": name,
            "call": call,
            "rank": self.ep_rank,
            "tokens": int(ids.shape[0]),
            "physical": ids.tolist(),
            "weight": [[round(float(x), 6) for x in r] for r in weights],
            "where": where,
            "logical": experts if logical is not None else None,
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(entry) + "\n")
        self.lines += 1


class EPIdsContract(enum.Enum):
    """Who handles the routed ids a rank does not own, per vllm-xpu-kernels."""

    # XpuFusedMoe.apply skips negative, out-of-range and unowned ids and clears
    # its own rows_per_expert: the layer passes the routed ids as they are.
    OP_HANDLES_IDS = "op"
    # apply takes ids_valid / rows_per_expert: the layer maps unrouted ids to
    # an unowned sentinel and zeroes the counts in one kernel.
    IDS_VALID = "ids_valid"
    # Neither: the layer maps unrouted ids with torch.where and the fused MoE
    # keeps its padding-row mask.
    PADDING_MASK = "padding_mask"


# Class attributes XpuFusedMoe sets when apply() itself handles unowned ids
# and clears rows_per_expert. Both are needed for EPIdsContract.OP_HANDLES_IDS.
FUSED_MOE_OP_MARKERS = ("HANDLES_UNOWNED_IDS", "CLEARS_ROWS_PER_EXPERT")


@functools.cache
def _apply_takes_entry() -> bool:
    """Whether XpuFusedMoe.apply takes x_q and shared (and returns whether it
    folded the shared term)."""
    params = inspect.signature(XpuFusedMoe.apply).parameters
    return "x_q" in params and "shared" in params


def eplb_route_sentinel(global_num_experts: int) -> int | None:
    """VLLM_XPU_MOE_ROUTE_FUSED: the id this rank's XPU fused MoE writes for
    unrouted (-1) ids under expert parallelism with EPLB, for the router's
    EPLB mapping kernel to write in the same launch: ``global_num_experts - 1``
    on EP rank 0, else 0, as in ``XPUExperts.apply``. None where the experts
    pass the ids on as they are (VLLM_XPU_MOE_EPLB_OP_IDS=1 on a kernels build
    that filters them), without expert parallelism, or with data parallelism
    (the ids are dispatched between ranks)."""
    from vllm.distributed import get_dp_group, get_ep_group

    if get_ep_group().world_size <= 1 or get_dp_group().world_size > 1:
        return None
    if (
        fused_moe_ep_contract() is EPIdsContract.OP_HANDLES_IDS
        and envs.VLLM_XPU_MOE_EPLB_OP_IDS
    ):
        return None
    return global_num_experts - 1 if get_ep_group().rank_in_group == 0 else 0


@functools.cache
def fused_moe_ep_contract() -> EPIdsContract:
    """What the installed XpuFusedMoe does with the routed ids, read once."""
    if all(getattr(XpuFusedMoe, name, False) for name in FUSED_MOE_OP_MARKERS):
        return EPIdsContract.OP_HANDLES_IDS
    params = inspect.signature(XpuFusedMoe.apply).parameters
    if "ids_valid" in params and "rows_per_expert" in params:
        return EPIdsContract.IDS_VALID
    return EPIdsContract.PADDING_MASK


def ep_ids_contract_for(moe_config: FusedMoEConfig) -> EPIdsContract:
    """The contract an expert-parallel layer uses. With EPLB the layer keeps
    rewriting the ids itself: rebalancing changes which experts a rank owns,
    and that path was not validated with the op filtering them.
    VLLM_XPU_MOE_EPLB_OP_IDS=1 lets the op filter them under EPLB too (no
    sentinel kernel per layer)."""
    contract = fused_moe_ep_contract()
    eplb_op_ids = False
    if (
        contract is EPIdsContract.OP_HANDLES_IDS
        and moe_config.moe_parallel_config.enable_eplb
    ):
        if envs.VLLM_XPU_MOE_EPLB_OP_IDS:
            eplb_op_ids = True
        else:
            contract = EPIdsContract.IDS_VALID
    if moe_config.ep_size <= 1:
        return contract
    if eplb_op_ids:
        logger.info_once(
            "XPU MoE expert parallelism with EPLB: the fused MoE filters "
            "unowned ids and clears its expert counts; no sentinel kernel "
            "(VLLM_XPU_MOE_EPLB_OP_IDS=1).",
            scope="process",
        )
        return contract
    logger.info_once(
        "XPU MoE expert parallelism: %s.",
        {
            EPIdsContract.OP_HANDLES_IDS: "the fused MoE filters unowned ids and "
            "clears its expert counts; the routed ids are passed as they are",
            EPIdsContract.IDS_VALID: "unrouted ids are mapped to an unowned "
            "sentinel and the expert counts zeroed in one kernel (ids_valid)",
            EPIdsContract.PADDING_MASK: "vllm-xpu-kernels' XpuFusedMoe.apply takes "
            "no ids_valid / rows_per_expert; the fused MoE keeps its padding-row "
            "mask",
        }[contract],
        scope="process",
    )
    return contract


class XPUExperts(LoRAExpertsMixin, mk.FusedMoEExpertsModular):
    # Extra keyword arguments for every XpuFusedMoe.apply call.
    impl_apply_kwargs: dict = {}
    # Expert slots in device and host tiers, set by ExpertTiers.finalize.
    tiers: ExpertTiers | None = None
    # How a token's routed experts are summed (VLLM_XPU_MOE_COMBINE) and the
    # debug placement trace; set per instance in __init__. combine_explicit:
    # the variable is set (False: unset, and a layer with experts on the CPU
    # takes one sum per rank, see _tiered_combine_mode).
    combine_mode: str = "split"
    combine_explicit: bool = True
    placement_trace: "PlacementTrace | None" = None
    # apply() reads the weights of the XpuFusedMoe it builds on first use, and
    # stages those itself (staged_impl).
    reads_weight_args = False
    # The weights the XpuFusedMoe was built from (_build_impl) and the layer
    # whose quant config refreshes it on a rebuild; set in __init__, with
    # class defaults for instances built without it.
    _weight_bindings: tuple[torch.Tensor, torch.Tensor] | None = None
    # The impl whose weights are already in the kernel's layout: prepack runs
    # once per built impl (#69826), and never when the weight cache handed
    # over runtime-format bytes (is_weights_pre_processed).
    _prepacked_impl: "XpuFusedMoe | None" = None
    _layer: "RoutedExperts | None" = None

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(
            moe_config,
            quant_config,
            max_num_tokens,
            num_dispatchers,
        )
        self.gemm1_clamp_limit = quant_config.gemm1_clamp_limit
        self.fused_moe_impl: XpuFusedMoe | None = None
        self._weight_bindings: tuple[torch.Tensor, torch.Tensor] | None = None
        self._prepacked_impl: XpuFusedMoe | None = None
        self._layer: RoutedExperts | None = None
        self._lora_ones = torch.empty(0)
        self._expects_unquantized_inputs = self._uses_unquantized_inputs()
        self.ep_contract = ep_ids_contract_for(moe_config)
        # VLLM_XPU_MOE_COMBINE: "split" is the stock sum (see envs.py).
        self.combine_mode: str = envs.VLLM_XPU_MOE_COMBINE
        self.combine_explicit = envs.is_set("VLLM_XPU_MOE_COMBINE")
        trace = envs.VLLM_XPU_MOE_PLACEMENT_TRACE
        self.placement_trace = (
            PlacementTrace(trace, moe_config.ep_rank) if trace else None
        )

    @staticmethod
    def _uses_unquantized_inputs() -> bool:
        return torch.ops._xpu_C.is_xe2_arch() or torch.ops._xpu_C.is_xe3_arch()

    @property
    def expects_unquantized_inputs(self) -> bool:
        return self._expects_unquantized_inputs

    @staticmethod
    def activation_format() -> mk.FusedMoEActivationFormat:
        return mk.FusedMoEActivationFormat.Standard

    @staticmethod
    def _supports_expert_bias() -> bool:
        return True

    @staticmethod
    def _supports_current_device() -> bool:
        return current_platform.is_xpu()

    @staticmethod
    def _supports_no_act_and_mul() -> bool:
        return True

    @staticmethod
    def _supports_activation(activation: MoEActivation) -> bool:
        return activation in [
            MoEActivation.SILU,
            MoEActivation.GELU,
            MoEActivation.GELU_TANH,
            MoEActivation.SWIGLUOAI,
            MoEActivation.RELU2_NO_MUL,
            MoEActivation.CLAMPED_RELU2_NO_MUL,
        ]

    @staticmethod
    def _supports_parallel_config(moe_parallel_config: FusedMoEParallelConfig) -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (None, None),
            (kFp8StaticTensorSym, None),
            (kFp8StaticTensorSym, kFp8DynamicTensorSym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A

    def finalize_weight_and_reduce_impl(self) -> mk.TopKWeightAndReduce:
        return TopKWeightAndReduceNoOP()

    def _build_impl(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk: int,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
        layer_name: str | None = None,
    ) -> None:
        rebuild = self.fused_moe_impl is not None
        # The tensors as handed in, before any view: apply() rebuilds when it
        # is handed other ones (a weight reload).
        self._weight_bindings = (w1, w2)
        if (
            self.quant_config is not None
            and self.quant_config.weight_quant_dtype == "mxfp4"
        ):
            w1 = w1.view(torch.float4_e2m1fn_x2)
            w2 = w2.view(torch.float4_e2m1fn_x2)
        # A bind only: #69826 moved the [E, N, K] -> grouped-GEMM relayout out
        # of the constructor, so the parameters' storage is untouched here.
        # `prepack_weights()` does that, via `_prepack` below.
        self.fused_moe_impl = XpuFusedMoe(
            w13=w1,
            w13_scales=self.w1_scale,
            w13_bias=self.w1_bias,
            w2=w2,
            w2_scales=self.w2_scale,
            w2_bias=self.w2_bias,
            n_experts_per_token=topk,
            activation=_kernel_activation(activation).value,
            num_experts=self.moe_config.num_local_experts,
            ep_rank=self.moe_config.ep_rank,
            ep_size=self.moe_config.ep_size,
            expert_map=expert_map,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
        )
        # Off the forward path: once per layer at load, again only on a
        # rebuild, so the lines count the builds.
        logger.info(
            "XPU fused MoE built for %s (%s): build %d in this process, "
            "%d local experts.",
            layer_name or getattr(self._layer, "layer_name", None) or "a layer",
            "rebuild, new weight tensors" if rebuild else "first build",
            next(_IMPL_BUILDS),
            self.moe_config.num_local_experts,
        )

    def _prepack(self, impl: "XpuFusedMoe") -> None:
        """Settle one built impl's weights in the kernel's layout, once.

        #69826 moved the relayout out of the constructor into
        `prepack_weights()`; kernels before 0.1.18 relayout in the constructor
        and have no `prepack_weights`, so there is nothing to call there.
        Skipped when the weight cache already delivered runtime-format bytes
        (`is_weights_pre_processed`): those are packed already.
        """
        if impl is self._prepacked_impl:
            return
        prepack = getattr(impl, "prepack_weights", None)
        if prepack is not None and not is_weights_pre_processed():
            prepack()
        self._prepacked_impl = impl

    def _tier_impls(self, w1: torch.Tensor, w2: torch.Tensor, topk: int):
        assert self.tiers is not None
        assert self.w1_scale is not None and self.w2_scale is not None
        return self.tiers.impls(
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            topk,
            _kernel_activation(self.moe_config.activation).value,
            self.gemm1_clamp_limit,
        )

    def eplb_expert_weights(self, layer: torch.nn.Module) -> list[ExpertWeight] | None:
        if self.tiers is None:
            return None
        return list(self.tiers.eplb_weights())

    def finalize_weight_storage(self, layer: torch.nn.Module) -> None:
        """Build the XpuFusedMoe now, so the kernel's layout lands before EPLB
        (or anything else) takes views of the expert tensors.

        Both branches pack. A non-tiered layer is packed here (`_prepack`
        below); a tiered one is packed in `ExpertTiers.impls`, which calls the
        fast impl's `prepack_weights()` right after building it and never the
        slow rows, already in kernel layout.
        """
        w13 = getattr(layer, "w13_weight", None)
        w2 = getattr(layer, "w2_weight", None)
        if w13 is None or w2 is None:
            return
        if self.tiers is not None:
            # Built here, before the views are handed to EPLB. The pack lives
            # in `ExpertTiers.impls`: it must run between the fast tier's
            # construction and `_adopt_fast_rows`, which adopts it into a
            # reserved range where only the committed rows have memory, and
            # it must not run for the slow tier (`slow.w13` is a `.view()` of
            # rows already in kernel layout).
            self._tier_impls(w13, w2, self.moe_config.experts_per_token)
            return
        if self.fused_moe_impl is not None:
            return
        self._build_impl(
            w13,
            w2,
            self.moe_config.experts_per_token,
            self.moe_config.activation,
            getattr(layer, "expert_map", None),
            layer_name=getattr(layer, "layer_name", None),
        )
        assert self.fused_moe_impl is not None
        self._prepack(self.fused_moe_impl)

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        workspace1 = (0,)
        workspace2 = (0,)
        output = (M, K)
        return (workspace1, workspace2, output)

    def _weights_match(self, w1: torch.Tensor, w2: torch.Tensor) -> bool:
        return (
            self.fused_moe_impl is not None
            and self._weight_bindings is not None
            and w1 is self._weight_bindings[0]
            and w2 is self._weight_bindings[1]
        )

    def initialize_weights(
        self,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk: int,
        activation: MoEActivation,
        expert_map: torch.Tensor | None,
    ) -> None:
        """Bind XpuFusedMoe without prepacking; reuse while weight bindings match."""
        if self._weights_match(w1, w2):
            return
        if self._layer is not None:
            quant_config = self._layer.quant_method.get_fused_moe_quant_config(
                self._layer
            )
            assert quant_config is not None
            self.quant_config = quant_config
        # #69826 moved the kernel's own relayout out of the constructor into
        # `prepack_weights()`, so the bind is just a bind. `_build_impl` stays
        # the one place that constructs XpuFusedMoe (and the one that knows
        # the mxfp4 view); whoever settles the layout calls `_prepack`.
        self._build_impl(w1, w2, topk, activation, expert_map)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Bind XpuFusedMoe and prepack weights in place for this device's GEMM."""
        self._layer = cast("RoutedExperts", layer)
        if self.tiers is not None:
            # Tiered experts build their own impls over the tiered store
            # (`finalize_weight_storage` -> `_tier_impls`), and those must be
            # the first thing the bytes see: a full-size impl here would
            # relayout the rows the tier views address.
            return
        self.initialize_weights(
            self._layer.w13_weight,
            self._layer.w2_weight,
            self.moe_config.experts_per_token,
            self._layer.activation,
            self._layer.expert_map,
        )
        assert self.fused_moe_impl is not None
        # Prepacked once: `_prepack` carries the is_weights_pre_processed()
        # guard and the record of the impl it already settled, so a second
        # call (or `finalize_weight_storage` afterwards) does nothing.
        self._prepack(self.fused_moe_impl)

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        if apply_router_weight_on_input and self.moe_config.is_lora_enabled:
            raise NotImplementedError(
                "XPU MoE LoRA requires routing weights on the output."
            )
        if self.tiers is not None:
            if self._lora_context is not None:
                raise NotImplementedError(
                    "XPU MoE LoRA does not run on tiered experts."
                )
            self._apply_tiered(output, hidden_states, w1, w2, topk_weights, topk_ids)
            return
        if self.fused_moe_impl is None or (
            self._weight_bindings is not None and not self._weights_match(w1, w2)
        ):
            # Built here when finalize_weight_storage did not run, and rebuilt
            # when a weight reload binds new tensors. A fresh bind is unpacked
            # (#69826), so it is packed before the first apply reads it.
            self.initialize_weights(w1, w2, topk_ids.size(-1), activation, expert_map)
            assert self.fused_moe_impl is not None
            self._prepack(self.fused_moe_impl)
        assert self.fused_moe_impl is not None
        impl = staged_impl(self.fused_moe_impl, hidden_states.size(0), "experts")
        ep_kwargs: dict = {}
        if (
            self.moe_config.ep_size > 1
            and self.ep_contract is EPIdsContract.OP_HANDLES_IDS
        ):
            # The fused MoE reads topk_ids as a dense array; a router's strided
            # view must reach it contiguous (a no-op when it already is).
            topk_ids = topk_ids.contiguous()
        elif self.moe_config.ep_size > 1:
            # Avoid topk_ids = -1, remap them to an
            # expert not owned by this rank so they are skipped. The same
            # kernel zeroes rows_per_expert, and with every id valid the fused
            # MoE skips its padding-row mask.
            sentinel = global_num_experts - 1 if self.moe_config.ep_rank == 0 else 0
            if self.ep_contract is EPIdsContract.IDS_VALID:
                if self._router_wrote_sentinel(topk_ids, sentinel):
                    # VLLM_XPU_MOE_ROUTE_FUSED: the EPLB mapping kernel wrote
                    # the sentinel, and the fused MoE clears its counts.
                    rows_per_expert = torch.empty(
                        (impl.num_experts,), dtype=torch.int32, device=topk_ids.device
                    )
                else:
                    topk_ids, rows_per_expert = sentinel_ids_and_counts(
                        topk_ids, sentinel, impl.num_experts
                    )
                ep_kwargs = {"ids_valid": True, "rows_per_expert": rows_per_expert}
            else:
                topk_ids = torch.where(topk_ids < 0, sentinel, topk_ids)
        hooks = self._lora_apply_hooks(
            hidden_states, w1, w2, topk_weights, topk_ids, expert_map
        )
        clamp = self._relu2_clamp_hooks()
        if clamp:
            if hooks:
                raise NotImplementedError("XPU MoE LoRA does not run with CLAMPED_RELU2_NO_MUL.")
            hooks = clamp
        if self.moe_config.ep_size > 1 and self._combine_mode(a1q_scale) == "exact":
            captured = _Captured()
            impl.apply(
                output=output,
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                a1q_scale=a1q_scale,
                output_hook=captured,
                **self._relu2_clamp_hooks(),
                **self.impl_apply_kwargs,
                **ep_kwargs,
            )
            self._combine_exact(output, topk_weights, [captured.source()])
            return
        entry = self._entry_kwargs(hidden_states, a1q_scale)
        folded = impl.apply(
            output=output,
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            a1q_scale=a1q_scale,
            **self.impl_apply_kwargs,
            **ep_kwargs,
            **entry,
            **hooks,
        )
        if "shared" in entry:
            rows = entry_rows.current()
            assert rows is not None
            rows.folded = folded is True

    def _entry_kwargs(
        self, hidden_states: torch.Tensor, a1q_scale: torch.Tensor | None
    ) -> dict:
        """XPU MoE entry (fused_moe/xpu_moe_entry.py): the token rows already
        quantized at the MoE entry (x_q) and the shared expert's ungated
        output with its gate (shared), for a W4A8 apply that takes them."""
        rows = entry_rows.current()
        if (
            rows is None
            or not self.impl_apply_kwargs.get("w4a8")
            or a1q_scale is not None
            or not _apply_takes_entry()
        ):
            return {}
        kw: dict = {}
        if rows.q is not None and rows.share_rows and rows.holds(hidden_states):
            kw["x_q"] = (rows.q, rows.s)
            rows.readers.append("W4A8 routed experts")
        if rows.shared_pending is not None:
            kw["shared"] = rows.shared_pending
        return kw

    def _router_wrote_sentinel(self, topk_ids: torch.Tensor, sentinel: int) -> bool:
        """Whether the router's EPLB mapping kernel already wrote ``sentinel``
        for the unrouted ids (VLLM_XPU_MOE_ROUTE_FUSED) and the fused MoE clears
        rows_per_expert itself, so the sentinel kernel has nothing left to do."""
        if not envs.VLLM_XPU_MOE_ROUTE_FUSED:
            return False
        marked = getattr(topk_ids, "xpu_ids_sentinel", None) == sentinel
        clears = fused_moe_ep_contract() is EPIdsContract.OP_HANDLES_IDS
        if marked and clears:
            logger.info_once(
                "XPU MoE routing (VLLM_XPU_MOE_ROUTE_FUSED=1): the EPLB mapping "
                "kernel writes the unowned sentinel for unrouted ids; no "
                "sentinel kernel per layer.",
                scope="process",
            )
            return True
        logger.warning_once(
            "VLLM_XPU_MOE_ROUTE_FUSED=1, but %s; the sentinel kernel runs.",
            "the routed ids arrived without the router's sentinel mark"
            if not marked
            else "this vllm-xpu-kernels does not clear rows_per_expert itself",
            scope="process",
        )
        return False

    def _combine_mode(self, a1q_scale: torch.Tensor | None = None) -> str:
        """The VLLM_XPU_MOE_COMBINE mode this call runs; raises when a mode
        other than "split" cannot run here (it needs the fused MoE's
        output_hook, which takes unquantized activations and no W4A8)."""
        mode = self.combine_mode
        if mode == "split":
            return mode
        why = self._combine_refusal(mode, a1q_scale)
        if why is not None:
            raise ValueError(f"VLLM_XPU_MOE_COMBINE={mode}: not available: {why}")
        logger.info_once(
            "XPU MoE combine: %s (VLLM_XPU_MOE_COMBINE). %s",
            mode,
            "One sum over both expert tiers of a rank, independent of the tiers."
            if mode == "rank"
            else "Per-expert outputs exchanged between the expert-parallel "
            "ranks and summed once in top-k order: independent of the rank "
            "and tier of every expert.",
            scope="process",
        )
        return mode

    def _combine_refusal(
        self, mode: str, a1q_scale: torch.Tensor | None = None
    ) -> str | None:
        """Why the per-pair sums of ``mode`` ("rank" / "exact") cannot run
        here, or None."""
        if not fused_moe_has_output_hook():
            return (
                "the installed vllm-xpu-kernels' XpuFusedMoe.apply has no output_hook"
            )
        if self.impl_apply_kwargs.get("w4a8"):
            return "the W4A8 experts path runs no output_hook"
        if a1q_scale is not None:
            return "the activations are quantized"
        if mode == "exact" and getattr(self.moe_config, "dp_size", 1) > 1:
            return "data parallelism: the ranks do not hold the same tokens"
        return None

    def _tiered_combine_mode(self, cpu: Any) -> str:
        """The combine of a tiered layer. With experts computed on the CPU
        and VLLM_XPU_MOE_COMBINE unset, one sum per rank ("rank"): the CPU's
        pairs are summed with the card's in top-k order, in fp32, rounded
        once, as the card-only layer sums them, so the result does not depend
        on which tier holds which expert (the per-tier sums round each tier's
        part and the CPU's part to bf16 and add them in bf16). Setting the
        variable (split included) takes that mode as before; without the
        CPU tier nothing changes. The expert cache moves experts between the
        tiers by timing, so it takes "rank" too, and refuses without it."""
        if self.combine_explicit or self.combine_mode != "split":
            return self._combine_mode()
        cached = self.tiers is not None and self.tiers.cache is not None
        if cpu is None and not cached:
            return "split"
        why = self._combine_refusal("rank")
        if cached:
            if why is not None:
                raise ValueError(
                    "--cpu-offload-expert-cache: which tier an expert is in "
                    "depends on timing, and the sum that does not depend on the "
                    f"tier is not available ({why}); VLLM_XPU_MOE_COMBINE=split "
                    "accepts results that vary in the last bits"
                )
            return "rank"
        if why is not None:
            logger.warning_once(
                "XPU MoE with experts computed on the CPU: the routed sum stays "
                "per tier (%s), so a token's result depends on which tier holds "
                "each of its experts.",
                why,
                scope="process",
            )
            return "split"
        logger.info_once(
            "XPU MoE with experts computed on the CPU: one sum per rank over "
            "the card's, the pinned rows' and the CPU's experts, in top-k order "
            "(VLLM_XPU_MOE_COMBINE unset; =split keeps the per-tier sums).",
            scope="process",
        )
        return "rank"

    def _combine_exact(
        self,
        output: torch.Tensor,
        topk_weights: torch.Tensor,
        sources: list[tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        if self.moe_config.ep_size > 1:
            from vllm.distributed.parallel_state import get_ep_group

            all_reduce = get_ep_group().all_reduce
        else:

            def all_reduce(t: torch.Tensor) -> torch.Tensor:
                return t

        combine_exact(
            output, topk_weights, sources, self.moe_config.ep_rank, all_reduce
        )

    def _apply_tiered(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> None:
        """Experts in the fast slots plus experts in the slow slots, summed;
        with host slots, plus the experts the CPU computes (their inputs go
        to the host before the card's experts are enqueued, and the host
        waits for those inputs only, so the CPU works while the card does)."""
        tiers = self.tiers
        assert tiers is not None
        fast, slow = self._tier_impls(w1, w2, topk_ids.size(-1))
        if self.moe_config.ep_size > 1:
            topk_ids = remap_unrouted(
                topk_ids, tiers.num_global, self.moe_config.ep_rank
            )
        if self.placement_trace is not None and self.placement_trace.active():
            self.placement_trace.record(tiers, topk_ids, topk_weights)
        cpu = getattr(tiers, "cpu", None)
        clamp = self._relu2_clamp_hooks()
        if clamp and cpu is not None:
            raise NotImplementedError(
                "The CPU expert tier does not run CLAMPED_RELU2_NO_MUL."
            )
        mode = self._tiered_combine_mode(cpu)
        if cpu is not None and mode != "split":
            # VLLM_CPU_EXPERTS_EDDY: while a step's book is open, rows that
            # need the CPU park here instead of the batch waiting.
            book = xpu_eddy.current_book()
            if book is not None:
                book.moe_layer(
                    self, fast, slow, output, hidden_states, topk_weights, topk_ids
                )
                return
            xpu_eddy.drain_host_for_sync_path()
        if cpu is None:
            pending = None
        elif mode == "split":
            pending = cpu.post(tiers, hidden_states, topk_ids, topk_weights)
        else:  # the per-pair sum: the router weights stay on the card
            pending = cpu.post(
                tiers, hidden_states, topk_ids, topk_weights, weights=False
            )
        if mode != "split":
            captured = (_Captured(), _Captured())
            fast.apply(
                output=output,
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output_hook=captured[0],
                **self.impl_apply_kwargs,
                **clamp,
            )
            # The slow call's own sum lands here and is not used.
            slow_out = torch.empty_like(output)
            slow_impl = staged_impl(slow, hidden_states.size(0), "slow")
            if slow_impl is slow and envs.VLLM_XPU_EXPERT_COPY_IN:
                slow_impl = copy_in_impl(slow, topk_ids, "slow")
            slow_impl.apply(
                output=slow_out,
                hidden_states=hidden_states,
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                output_hook=captured[1],
                **self.impl_apply_kwargs,
                **clamp,
            )
            sources = [c.source() for c in captured]
            if pending is not None:
                assert cpu is not None
                enqueued = getattr(cpu, "card_enqueued", None)
                if enqueued is not None:
                    enqueued(pending, output.device)
                takes_async = getattr(cpu, "takes_async", None)
                on_host_thread = takes_async is not None and takes_async(pending)
                may_stage = getattr(cpu, "may_stage", None)
                lists_here = may_stage is None or may_stage(pending)
                drain = getattr(cpu, "drain", None)
                if drain is not None and (not on_host_thread or lists_here):
                    # staging below lists on this thread, and a layer call
                    # on this thread computes here: the host thread first
                    drain()
                # Prefill staging (stage_min_tokens / stage_min_calls) as in
                # the per-tier sum:
                # the staged experts' pairs come from the card's call over
                # the staging rows, the CPU computes the others. With the
                # host thread, the staged copies and the call are enqueued
                # before the card's wait for the host word.
                stage = getattr(cpu, "stage", None)
                staged = None if stage is None else stage(pending, output.device)
                if staged is not None:
                    hook = _Captured()
                    staged.apply(
                        output=torch.empty_like(output),
                        hidden_states=hidden_states,
                        topk_weights=topk_weights,
                        topk_ids=topk_ids,
                        output_hook=hook,
                        **self.impl_apply_kwargs,
                    )
                    sources.append(hook.source())
                if on_host_thread:
                    # VLLM_CPU_EXPERTS_ASYNC: a host thread computes the
                    # CPU's rows (the pairs not staged); the card waits for
                    # them, this thread does not, and every pair's row slot
                    # and the map come over.
                    host = cpu.finish_pairs_async(pending, output.device)
                else:
                    host = cpu.finish_pairs(pending, output.device)
                if host is not None:
                    sources.append((host.rows, host.row_map))
            if mode == "rank":
                sum_topk(output, topk_weights, sources)
            else:
                self._combine_exact(output, topk_weights, sources)
            return
        fast.apply(
            output=output,
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            **self.impl_apply_kwargs,
            **clamp,
        )
        slow_out = torch.empty_like(output)
        # Large steps read the slow tier from a device copy
        # (--cpu-offload-stage-min-tokens).
        staged_impl(slow, hidden_states.size(0), "slow").apply(
            output=slow_out,
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            **self.impl_apply_kwargs,
            **clamp,
        )
        output.add_(slow_out)
        if pending is not None:
            assert cpu is not None
            # Prefill staging (stage_min_tokens / stage_min_calls): CPU-tier
            # experts of this call go to the card through staging rows; the
            # CPU computes the rest meanwhile. Staging lists on this thread:
            # the host thread (VLLM_CPU_EXPERTS_ASYNC) finishes first.
            drain = getattr(cpu, "drain", None)
            if drain is not None:
                drain()
            stage = getattr(cpu, "stage", None)
            staged = None if stage is None else stage(pending, output.device)
            if staged is not None:
                stage_out = torch.empty_like(output)
                staged.apply(
                    output=stage_out,
                    hidden_states=hidden_states,
                    topk_weights=topk_weights,
                    topk_ids=topk_ids,
                    **self.impl_apply_kwargs,
                )
                output.add_(stage_out)
            host_out = cpu.finish(pending, output.device)
            if host_out is not None:
                output.add_(host_out)

    def _relu2_clamp_hooks(self) -> dict[str, Callable[..., None]]:
        """CLAMPED_RELU2_NO_MUL (Mistral 5) on the kernel's RELU2_NO_MUL: the tanh clamp runs on the GEMM1 output
        in the activation hook (before the kernel's activation), rounded to the output dtype as the reference
        `apply_moe_activation` does, so relu(clamped)^2 matches it. {} for every other activation."""
        if self.moe_config.activation != MoEActivation.CLAMPED_RELU2_NO_MUL:
            return {}
        limit = self.moe_config.activation_clamped_relu2_limit
        assert limit is not None, "CLAMPED_RELU2_NO_MUL requires activation_clamped_relu2_limit"
        limit = float(limit)

        def clamp(gemm1_output: torch.Tensor, row_map: torch.Tensor) -> None:
            if gemm1_output.is_contiguous():
                tanh_clamp_(gemm1_output, limit)
            else:
                gemm1_output.copy_((limit * torch.tanh(gemm1_output.float() / limit)).to(gemm1_output.dtype))

        return {"activation_hook": clamp}

    def _lora_apply_hooks(
        self,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> dict[str, Callable[..., None]]:
        """The LoRA hooks of one apply, or {} without a LoRA context. They take
        the fused MoE's activation and output hooks, which the W4A8 path and
        the per-expert combines (VLLM_XPU_MOE_COMBINE) do not offer."""
        ctx = self._lora_context
        if ctx is None:
            return {}
        if self.impl_apply_kwargs.get("w4a8"):
            raise NotImplementedError("XPU MoE LoRA does not run on W4A8 experts.")
        if self.combine_mode != "split":
            raise NotImplementedError(
                f"XPU MoE LoRA needs VLLM_XPU_MOE_COMBINE=split, not "
                f"{self.combine_mode}."
            )
        return self._lora_hooks(ctx, hidden_states, topk_weights, topk_ids, expert_map)

    def _lora_hooks(
        self,
        ctx: MoELoRAContext,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> dict[str, Callable[..., None]]:
        """Builds XpuFusedMoe hooks that add the LoRA deltas in place.

        gemm1_output / act_output / gemm2_output hold one row per
        (token, topk) pair grouped by expert; `row_map` gives each pair's
        row (-1 for skipped pairs), so the LoRA kernels read and accumulate
        into those rows directly.
        """
        impl = self.fused_moe_impl
        assert impl is not None
        num_tokens, top_k = topk_ids.shape
        # The LoRA config lookup only reads the logical [E, N, K] shapes. The
        # stored weights cannot provide them for every recipe (XpuFusedMoe
        # relayouts bf16 to [E, K, N]; int4 is packed), so pass shape-only
        # meta tensors. They allocate no memory, and the real weights held by
        # fused_moe_impl are untouched.
        inter_size = impl.inter_size * impl.inter_size_scale
        hidden_size = hidden_states.shape[-1]
        w1_shape = torch.empty(
            (ctx.local_num_experts, 2 * impl.inter_size, hidden_size), device="meta"
        )
        w2_shape = torch.empty(
            (ctx.local_num_experts, hidden_size, inter_size), device="meta"
        )
        # moe_gather applies the routing weights to base and LoRA outputs.
        if self._lora_ones.shape[0] < num_tokens:
            self._lora_ones = torch.ones_like(topk_weights)
        unweighted = self._lora_ones[:num_tokens]
        w13_meta: tuple = ()

        def activation_hook(gemm1_output: torch.Tensor, row_map: torch.Tensor):
            nonlocal w13_meta
            w13_meta = self.apply_w13_lora(
                ctx,
                y=gemm1_output,
                x=hidden_states,
                topk_ids=topk_ids,
                topk_weights=unweighted,
                expert_map=expert_map,
                w1=w1_shape,
                w2=w2_shape,
                num_tokens=num_tokens,
                top_k_num=top_k,
                row_map=row_map.view(-1),
            )

        def output_hook(
            gemm2_output: torch.Tensor,
            act_output: torch.Tensor,
            row_map: torch.Tensor,
        ):
            sorted_token_ids, expert_ids, num_tokens_post_padded, token_lora_map = (
                w13_meta
            )
            self.apply_w2_lora(
                ctx,
                y=gemm2_output.view(num_tokens, top_k, -1),
                x=act_output,
                topk_weights=unweighted,
                sorted_token_ids_lora=sorted_token_ids,
                expert_ids_lora=expert_ids,
                num_tokens_post_padded_lora=num_tokens_post_padded,
                token_lora_mapping=token_lora_map,
                num_tokens=num_tokens,
                w1=w1_shape,
                w2=w2_shape,
                top_k_num=top_k,
                row_map=row_map.view(-1),
            )

        return dict(activation_hook=activation_hook, output_hook=output_hook)


class XPUExpertsFp8(XPUExperts):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(
            moe_config,
            quant_config,
            max_num_tokens,
            num_dispatchers,
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kFp8StaticTensorSym, None),
            (kFp8StaticTensorSym, kFp8DynamicTensorSym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A


class XPUExpertsMxFp8(XPUExpertsFp8):
    @staticmethod
    def supports_lora() -> bool:
        return False

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(
            moe_config,
            quant_config,
            max_num_tokens,
            num_dispatchers,
        )
        assert quant_config.quant_dtype == "mxfp8"

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kMxfp8Static, None),
            (kMxfp8Static, kMxfp8Dynamic),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A


class XPUExpertsBlockFp8(XPUExperts):
    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(
            moe_config,
            quant_config,
            max_num_tokens,
            num_dispatchers,
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        SUPPORTED_W_A = [
            (kFp8Static128BlockSym, kFp8Dynamic128Sym),
        ]
        return (weight_key, activation_key) in SUPPORTED_W_A


class XPUExpertsWNA16(XPUExperts):
    """W4A16 INT4-symmetric MoE backed by `xpu_fused_moe(is_int4=True)`.

    Weight layout when `is_int4=True` (per `xpu_fused_moe` docstring):
        w13: [num_experts, 2*inter_size, hidden_size]   contiguous int4-packed
        w13_scales: [num_experts, 2*inter_size, hidden_size // group_size]
        w2:  [num_experts, hidden_size, inter_size]     contiguous int4-packed
        w2_scales:  [num_experts, hidden_size, inter_size // group_size]

    Pairs with `INCXPULinearMethod` for the linear layers; together they
    cover full-attn + MoE on Intel XPU end-to-end without IPEX.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(
            moe_config,
            quant_config,
            max_num_tokens,
            num_dispatchers,
        )

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (weight_key, activation_key) in (
            (kInt4Static, None),
            (kInt4Static32, None),
        )


def xpu_w4a8_moe_available() -> bool:
    """Whether vllm-xpu-kernels has the W4A8 grouped GEMM."""
    return current_platform.is_xpu() and hasattr(
        torch.ops._xpu_C, "cutlass_grouped_gemm_w4a8"
    )


def w4a8_prep() -> str:
    """What the installed vllm-xpu-kernels' W4A8 apply runs around its GEMMs,
    for the boot log."""
    try:
        from vllm_xpu_kernels import moe_w4a8
    except ImportError:
        return "unknown (no vllm_xpu_kernels.moe_w4a8)"
    stock_prep = getattr(moe_w4a8, "stock_prep", None)
    if stock_prep is None:
        return (
            "padding mask, own zeroed counts and a torch re-count of "
            "rows_per_expert (this vllm-xpu-kernels has no lean prep)"
        )
    if stock_prep():
        return (
            "padding mask, own zeroed counts and a torch re-count of "
            "rows_per_expert (VLLM_XPU_W4A8_STOCK_PREP=1)"
        )
    return "no padding mask, the remap fills rows_per_expert (lean prep)"


class XPUExpertsW4A8Int(XPUExpertsWNA16):
    """INT4 symmetric g128 experts with dynamic per-token INT8 activations.

    Same weights and layout as `XPUExpertsWNA16`. vllm-xpu-kernels quantizes the
    tokens to int8 once before each grouped GEMM and runs the Xe2 s8 x s4 DPAS
    grouped GEMM on the int4 weights as stored (`XpuFusedMoe.apply(w4a8=True)`).
    Selected with `quantization_config.moe.activation: int8_per_token`. A layer
    the W4A8 GEMM cannot take (activation other than SiLU, a clamp, N or K not
    a multiple of 64) keeps the W4A16 path, with a warning.
    """

    impl_apply_kwargs = {"w4a8": True}

    @staticmethod
    def supports_lora() -> bool:
        # The W4A8 grouped GEMM takes no LoRA hooks (see _lora_apply_hooks).
        return False

    @staticmethod
    def _supports_current_device() -> bool:
        return xpu_w4a8_moe_available()

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return activation_key == kInt8DynamicTokenSym and (
            XPUExpertsWNA16._supports_quant_scheme(weight_key, None)
        )

    def apply(self, *args, **kwargs):
        super().apply(*args, **kwargs)
        if getattr(self, "_w4a8_reported", False) or self.fused_moe_impl is None:
            return
        self._w4a8_reported = True
        # The kernels record on the first call why a layer cannot run W4A8
        # (None: it ran W4A8).
        reason = getattr(self.fused_moe_impl, "_w4a8_why", None)
        if reason is None:
            logger.info_once(
                "XPU MoE W4A8: int4 g128 experts with dynamic per-token int8 "
                "activations (s8 x s4 grouped GEMM).",
                scope="process",
            )
            logger.info_once(
                "XPU MoE W4A8 prep around the GEMMs: %s.", w4a8_prep(), scope="process"
            )
        else:
            logger.warning_once(
                "XPU MoE W4A8 requested, but %s: this layer keeps W4A16.",
                reason,
                scope="process",
            )


class XPUExpertsMxFp4(XPUExperts):
    @classmethod
    def activation_key(cls) -> QuantKey | None:
        return None if cls._uses_unquantized_inputs() else kMxfp4Dynamic

    @staticmethod
    def prepare_mxfp4_weights(
        layer: torch.nn.Module,
        w13_weight: torch.Tensor,
        w2_weight: torch.Tensor,
        w13_weight_scale: torch.Tensor,
        w2_weight_scale: torch.Tensor,
        w13_bias: torch.Tensor | None,
        w2_bias: torch.Tensor | None,
        activation_key: QuantKey | None,
    ) -> mk.Mxfp4MoEWeights:
        # The XPU kernels read the checkpoint layout.
        return (
            w13_weight,
            w2_weight,
            w13_weight_scale,
            w2_weight_scale,
            w13_bias,
            w2_bias,
        )

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(
            moe_config,
            quant_config,
            max_num_tokens,
            num_dispatchers,
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        # K = a1q.size(-1). When activations are pre-quantized packed mxfp4,
        # K is the packed hidden_size (= logical / 2); the kernel output is at
        # logical hidden_size (2 * K). When unquantized (bf16), K is already
        # the logical size.
        logical_K = K if self.expects_unquantized_inputs else 2 * K
        return (0,), (0,), (M, logical_K)

    @staticmethod
    def _supports_quant_scheme(
        weight_key: QuantKey | None,
        activation_key: QuantKey | None,
    ) -> bool:
        return (
            current_platform.is_xpu()
            and weight_key == kMxfp4Static
            and activation_key == XPUExpertsMxFp4.activation_key()
        )
