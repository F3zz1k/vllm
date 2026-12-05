# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 op dispatch (XPU port).

`VLLM_INKLING2_OPS=triton` (default on XPU, and on CPU under
TRITON_INTERPRET=1) runs the Triton kernels; `ref` the torch references of
`ref.py` (CPU default; not graph-capturable).
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

from vllm.logger import init_logger

from . import ref
from .ref import log_scaling_tau, message_blend, rms_norm, route  # noqa: F401

logger = init_logger(__name__)


def _backend() -> str:
    b = os.environ.get("VLLM_INKLING2_OPS")
    if b:
        return b
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "triton"
    return "triton" if hasattr(torch, "xpu") and torch.xpu.is_available() else "ref"


BACKEND = _backend()


def ref_interp() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def attn_res(stack: torch.Tensor, n: int, last: torch.Tensor, addend: torch.Tensor | None,
             queries: torch.Tensor, norm_weight: torch.Tensor | None = None,
             norm_eps: float = 1e-6, quant: bool = False):
    """Block AttnRes over `[*stack[:n], last (+ addend)]` with normalized values,
    one mix per query row: fp32 `(Q, T, D)`, or bf16 RMS-normalized with the
    matching row of `norm_weight` `(Q, D)` (the next sublayer's norm, fused). With
    `quant`: (out, int8 rows or None), the rows for an int8 GEMM, fused at decode sizes."""
    if BACKEND == "triton" and (last.is_xpu or ref_interp()):
        from .triton_attn_res import attn_res as tri

        return tri(stack[:n], last.contiguous(), None if addend is None else addend.contiguous(),
                   queries.contiguous(), None if norm_weight is None else norm_weight.contiguous(),
                   norm_eps, True, quant=quant and norm_weight is not None)
    partial = last.float() if addend is None else last.float() + addend.float()
    mixes = ref.attn_res(stack[:n], partial, queries)
    if norm_weight is None:
        return mixes
    out = torch.stack([ref.rms_norm(mixes[q], norm_weight[q], norm_eps)
                       for q in range(mixes.shape[0])])
    return (out, None) if quant else out


def qkr(attn, yq: torch.Tensor, tau: torch.Tensor | None, fused: bool):
    """q (T, H, D) and the relative logits (T, H, E) from the projection's q / r
    columns (`yq` rows: [q | r | ...]). `fused`: one Triton kernel (distance-order
    logits, for the SYCL attention); else the torch ops."""
    T = yq.shape[0]
    H, D, R = attn.num_heads, attn.head_dim, attn.d_rel
    if fused:
        from .triton_glue import qkr_prep

        return qkr_prep(yq, attn.q_scale, attn.r_scale, tau, attn.rel_proj, H, D, R, H * D,
                        attn.qk_clip, attn.rel_clip)
    q = qr_norm(yq[:, :H * D].view(T, H, D), attn.q_scale, attn.qk_clip, tau)
    r = qr_norm(yq[:, H * D:H * D + H * R].view(T, H, R), attn.r_scale, attn.rel_clip, tau)
    return q, rel_logits(r, attn.rel_proj, attn)


def blend(layer, s: slice, dests: torch.Tensor, messages: torch.Tensor, norm_w: torch.Tensor,
          eps: float) -> torch.Tensor:
    """Loop controllers of streams `s` then the next sublayer's RMSNorm: fp32 `(S, T, D)`
    dests / messages -> bf16 `(S, T, D)`. h = down(cat(rms(dest), rms(message))) (bf16
    GEMM), [gain; forget](h) (fp32 GEMM), (1 - tanh(forget)) dest + tanh(gain) message."""
    if BACKEND == "triton" and dests.is_xpu:
        from .triton_glue import blend_out, blend_prep

        cat = blend_prep(dests, messages)
        h = torch.bmm(cat, layer.ctrl_down[s].transpose(1, 2)).float()
        gf = torch.bmm(h, layer.ctrl_gf[s].transpose(1, 2))
        return blend_out(gf, dests, messages, norm_w, eps)
    rms = ref.unweighted_rms
    cat = torch.cat([rms(dests), rms(messages)], -1).to(layer.ctrl_down.dtype)
    h = torch.bmm(cat, layer.ctrl_down[s].transpose(1, 2)).float()
    gf = torch.bmm(h, layer.ctrl_gf[s].transpose(1, 2))
    D = dests.shape[-1]
    x = (1 - torch.tanh(gf[..., D:])) * dests + torch.tanh(gf[..., :D]) * messages
    return ref.rms_norm(x, norm_w[:, None, :], eps)


def add3(last: torch.Tensor, addend: torch.Tensor | None, m: torch.Tensor) -> torch.Tensor:
    """(last (+ addend) + m) in fp32, rounded to bf16 once (the layer output)."""
    y = last.float() if addend is None else last.float() + addend.float()
    return (y + m.float()).to(torch.bfloat16)


def qr_norm(x: torch.Tensor, scale: torch.Tensor, clip: float,
            tau: torch.Tensor | None) -> torch.Tensor:
    """bf16 `(T, H, d)`: learned scale + L2 clip (rounded), then the log
    scaling `tau` (rounded again), as the reference's two modules."""
    y = ref.l2_clip(x.float() * scale.float(), clip).to(torch.bfloat16)
    if tau is not None:
        y = (y.float() * tau[:, None, None]).to(torch.bfloat16)
    return y


def conv(owner, md, stream: str, x: torch.Tensor, weight: torch.Tensor,
         dyn: torch.Tensor | None = None, norm: int = 0, clip: float = 0.0, eps: float = 1e-6,
         kv_owner=None, kv_md=None, last: torch.Tensor | None = None,
         addend: torch.Tensor | None = None) -> torch.Tensor:
    """Short conv of one stream over the visit's conv state (static taps, or
    dynamic with `dyn`), then optionally a per-head norm (1 = L2 clip, 2 =
    unweighted RMS) and a store into the visit's KV cache (K for stream 'k',
    V for 'v'). Returns bf16 `(T, C)`; with `last` (and `addend`), the layer output
    last (+ addend) + conv in fp32, rounded once. Updates the conv state."""
    T = x.shape[0]
    off, hph = owner.layout.stream(stream)
    have_md = md is not None and owner.state.numel() > 0
    if BACKEND == "triton" and have_md:
        from .triton_sconv import short_conv

        kv = kv_owner.kv() if (kv_owner is not None and kv_md is not None) else None
        return short_conv(x, owner.state, off, hph, owner.layout.width, md.seq_idx[:T],
                          md.query_start[:T], md.query_start_loc, md.block_table, md.seq_lens,
                          weight, dyn=dyn, norm=norm, clip=clip, eps=eps, kv=kv,
                          kv_slots=None if kv is None else kv_md.slot_mapping[:T],
                          kv_off=0 if stream == "k" else hph,
                          last=None if last is None else last.contiguous(),
                          addend=None if addend is None else addend.contiguous(),
                          align=md.align, state_block_size=md.state_block_size,
                          num_accepted=md.num_accepted_tokens if owner.spec else None,
                          spec=owner.spec)
    k = owner.kernel_size
    if have_md:
        assert owner.spec == 0, "reference conv: no speculative decoding"
        nreq = md.num_reqs
        qsl = md.query_start_loc[:nreq + 1].tolist()
        lens = md.seq_lens[:nreq].tolist()
        cols = [max(n - 1, 0) // md.state_block_size if md.align else 0 for n in lens]
        slots = [int(md.block_table[r, cols[r]]) for r in range(nreq)]
        init = [lens[r] > qsl[r + 1] - qsl[r] for r in range(nreq)]
        hist = ref.conv_history_state(owner.state, owner.layout, stream, x, qsl, slots, init, k)
    else:
        hist = x.new_zeros((T, k, x.shape[1]), dtype=torch.float32)
        hist[:, -1] = x.float()
    if dyn is None:
        y = ref.static_conv(hist, weight).to(torch.bfloat16)
    else:
        y = ref.dynamic_conv(hist, weight, dyn, owner.layout.num_heads).to(torch.bfloat16)
    if norm:
        yh = y.view(T, -1, hph).float()
        yh = ref.l2_clip(yh, clip) if norm == 1 else ref.unweighted_rms(yh, eps)
        y = yh.to(torch.bfloat16).view(T, -1)
    if kv_owner is not None and kv_md is not None and kv_owner.kv_cache.numel() > 0:
        slots = kv_md.slot_mapping[:T]
        valid = slots >= 0
        cache = kv_owner.kv()
        page = cache.shape[2]
        o = 0 if stream == "k" else hph
        cache[slots[valid] // page, :, slots[valid] % page, o:o + hph] = (
            y[valid].view(-1, owner.layout.num_heads, hph).to(cache.dtype))
    return y if last is None else add3(last, addend, y)


def _use_sycl_attention() -> bool:
    if os.environ.get("VLLM_INKLING2_ATTN", "sycl") != "sycl" or BACKEND != "triton":
        return False
    from . import sycl_attention

    return sycl_attention.available()


def rel_logits(r: torch.Tensor, proj: torch.Tensor, attn) -> torch.Tensor:
    """(T, H, E) relative logits r @ proj (bf16, as the reference). The Triton
    kernel takes them reversed along E (from a flipped copy of proj, free);
    the SYCL kernel in distance order."""
    if BACKEND == "triton" and not _use_sycl_attention():
        rev = getattr(attn, "_rel_proj_rev", None)
        if rev is None or rev.data_ptr() == 0 or rev.shape != proj.shape:
            rev = attn._rel_proj_rev = proj.flip(-1).contiguous()
        return torch.matmul(r, rev)
    return torch.matmul(r, proj)


def sycl_ready(owner) -> bool:
    """The SYCL attention (and the glue fused around it) serves this KV cache."""
    return _use_sycl_attention() and owner.kv_cache.shape[2] == 64


def attention(owner, md, q, rel_logits, sinks, scale: float, window: int | None,
              rel_extent: int, gate: torch.Tensor | None = None, quant: bool = False):
    """Attention over the visit's KV cache (K/V already stored by `conv`): (T, H, D)
    bf16, or with `gate` (T, H*D) the sigmoid-gated output (T, H*D) bf16. With `quant`
    (gated, decode sizes, SYCL path): (gated, (int8 rows, fp32 scales)) for an int8 GEMM."""
    T, H, D = q.shape
    out = torch.zeros_like(q)
    gated = None if gate is None else torch.empty((T, H * D), dtype=q.dtype, device=q.device)
    qbuf = None
    if quant and gate is not None and T <= 16 and sycl_ready(owner):
        qbuf = (torch.empty((T, H * D), dtype=torch.int8, device=q.device),
                torch.empty((T,), dtype=torch.float32, device=q.device))
    _attention_into(out, q, rel_logits, sinks, gated, gate, None if qbuf is None else qbuf[0],
                    None if qbuf is None else qbuf[1], owner=owner, scale=scale, window=window,
                    rel_extent=rel_extent)
    if gate is None:
        return out
    return (gated, qbuf) if quant else gated


_ROWWISE_MAX_Q = int(os.environ.get("VLLM_INKLING2_ROWWISE_MAX_Q", "16"))


_ROWWISE_CHECK = os.environ.get("VLLM_INKLING2_ROWWISE_CHECK") == "1"
_ROWWISE_SPLITS = os.environ.get("VLLM_INKLING2_ROWWISE_SPLITS")


def _check_rowwise(md, n, out, qlen):
    """Debug (VLLM_INKLING2_ROWWISE_CHECK=1, syncs): host-side bounds of the row-wise rows."""
    bt, lens, _ = (t.cpu() for t in out)
    qsl, sl = md.query_start_loc.cpu(), md.seq_lens.cpu()
    page = 64
    bad = []
    if int(qsl[-1]) != n:
        bad.append(f"qsl[-1]={int(qsl[-1])} n={n}")
    need = (lens + page - 1) // page
    if int(need.max()) > bt.shape[1]:
        bad.append(f"lens need {int(need.max())} blocks > table width {bt.shape[1]}")
    for i in range(n):
        ids = bt[i, :int(need[i])]
        if (ids < 0).any():
            bad.append(f"row {i}: negative block id, lens {int(lens[i])}")
            break
    if bad:
        logger.error("inkling2 rowwise check: %s; qsl %s seq_lens %s qlen %s max_q %s max_k %s",
                     bad, qsl.tolist()[:40], sl.tolist()[:40], qlen.cpu().tolist()[:40],
                     md.max_query_len, md.max_seq_len)


def _rowwise_metadata(md, n: int):
    """Per-token decode metadata for a batch of short queries: token j of request r (query
    length L_r, S_r keys) attends to its first S_r - L_r + 1 + j keys through r's block table.
    Never cached: under breakable XPU graphs the runner reuses metadata objects with their
    buffers updated in place, and a stale table of the same token count faults the device.
    """
    qsl = md.query_start_loc
    B = qsl.shape[0] - 1
    qlen = qsl[1:] - qsl[:-1]
    tok = torch.arange(n, device=qsl.device, dtype=qsl.dtype)
    # each token's request, bounded whatever the padding of query_start_loc
    req = torch.searchsorted(qsl[1:], tok, right=True).clamp_(max=B - 1)
    lens = (md.seq_lens[req] - qlen[req] + 1 + (tok - qsl[req])).clamp_(min=1)
    lens = lens.to(md.seq_lens.dtype)
    out = (md.block_table.index_select(0, req), lens,
           torch.arange(n + 1, device=qsl.device, dtype=qsl.dtype))
    if _ROWWISE_CHECK and not torch.xpu.is_current_stream_capturing():
        _check_rowwise(md, n, out, qlen)
    return out


def _attention_into(out, q, rel_logits, sinks, gated, gate, xq, xs, *, owner, scale, window,
                    rel_extent):
    """Writes `out` in place. The kernels take host-side lengths (max query / key
    length, token count), so under breakable XPU graphs this is an eager break: on
    replay it runs with the current step's metadata, looked up here, not the
    capture's."""
    from .. import cache  # the harness patches cache.layer_metadata

    md = cache.layer_metadata(owner.prefix)
    n_req = md.query_start_loc.shape[0] - 1
    n = md.num_actual_tokens
    # the SYCL kernels are built for 64-token KV pages only (vLLM's XPU block size)
    if _use_sycl_attention() and owner.kv_cache.shape[2] == 64:
        from . import sycl_attention

        bt, lens, qsl, max_q = md.block_table, md.seq_lens, md.query_start_loc, md.max_query_len
        if 1 < max_q <= _ROWWISE_MAX_Q:
            # short multi-token queries (speculative verify): one decode row per token, each
            # with its own causal key count, so the split-K decode kernel serves them (the
            # chunk-prefill kernel has no KV split: a few work-groups per layer at depth)
            bt, lens, qsl = _rowwise_metadata(md, n)
            max_q = 1
        decode = max_q <= 1
        # Fixed per layer type (not per context length): a graph replays the
        # split count it was captured with.
        splits = (int(os.environ.get("VLLM_INKLING2_DECODE_SPLITS_GLOBAL", "16"))
                  if window is None else 4) if decode else 1
        if decode and md.max_query_len > 1 and _ROWWISE_SPLITS:
            splits = int(_ROWWISE_SPLITS)
        if gated is not None:
            from .triton_glue import attn_post, attn_post_q

            _, lse = sycl_attention.rel_attention(
                q[:n], owner.kv(), rel_logits[:n], sinks[:n], bt, lens, qsl, scale, window,
                max_q, md.max_seq_len, num_splits=splits, out=out[:n], return_lse=True,
                kv_scales=owner.scales())
            if (_ROWWISE_CHECK and md.max_query_len > 1
                    and not torch.xpu.is_current_stream_capturing()):
                bad = ~torch.isfinite(out[:n].float()).all(-1).all(-1)
                if bool(bad.any()) or not bool(torch.isfinite(lse).all()):
                    rows = bad.nonzero().flatten()[:8].tolist()
                    logger.error("inkling2 rowwise: non-finite attention rows %s (window %s, "
                                 "rowwise %s): lens %s, lse finite %s", rows, window,
                                 max_q == 1, lens[rows].tolist() if max_q == 1 else None,
                                 bool(torch.isfinite(lse).all()))
            if xq is not None:
                attn_post_q(out, lse, sinks, gate, gated, n, xq, xs)
            else:
                attn_post(out, lse, sinks, gate, gated, n)
            return
        sycl_attention.rel_attention(q[:n], owner.kv(), rel_logits[:n], sinks[:n], bt, lens,
                                     qsl, scale, window, max_q, md.max_seq_len,
                                     num_splits=splits, out=out[:n], kv_scales=owner.scales())
        return
    if owner.fp8_dtype is not None:
        # Only profile runs get here (no pages, or the graph-memory profile's temporary
        # cache): get_kv_cache_spec refuses fp8 unless real pages are 64 tokens, and the
        # SYCL path serves those. Their output is discarded; the Triton kernels have no fp8.
        if not _use_sycl_attention():
            raise NotImplementedError("Inkling2 fp8 KV needs VLLM_INKLING2_ATTN=sycl")
        if owner.kv_cache.numel() > 0:
            logger.warning_once(
                "inkling2 fp8 KV: attention skipped on a cache of shape %s (not 64-token pages); "
                "harmless in a profile run, wrong output in serving",
                tuple(owner.kv_cache.shape))
        return
    if BACKEND == "triton":
        from .triton_attention import rel_attention

        decode = md.max_query_len <= 8
        splits = (16 if window is None else 8) if decode else 1
        rel_attention(q, owner.kv_cache, rel_logits, sinks, md.block_table, md.seq_lens,
                      md.query_start_loc, scale, window, rel_extent, n_req, out=out,
                      num_splits=splits, rel_reversed=True)
    else:
        out[:n] = ref.rel_attention(q[:n], rel_logits[:n], sinks[:n], owner.kv_cache,
                                    md.block_table, md.seq_lens, md.query_start_loc, scale,
                                    window, rel_extent)
    if gated is not None:
        gated.copy_((out.float().view(gated.shape) * torch.sigmoid(gate.float())).to(gated.dtype))


try:
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    _attention_into = eager_break_during_capture(_attention_into)
except ImportError:  # pragma: no cover
    pass


# prefill-sized batches use the optional fp8 / bf16 expert copy (VLLM_INKLING2_PREFILL_EXPERTS)
PREFILL_EXPERT_MIN_TOKENS = 64


def _fused_moe(moe, prefill: bool = False):
    attr = "_prefill_kernel" if prefill else "_kernel"
    k = getattr(moe, attr, None)
    if k is None:
        from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe

        t = (moe.prefill_store if prefill else moe.store).t
        # The stores hold the grouped GEMM's own [E, K, N] layout. vllm-xpu-kernels 0.1.17+
        # takes vLLM's loaded [E, N, K] and rewrites it in place unless the weight carries
        # this mark (0.1.16 read the kernel layout directly and only checks the mark for int4).
        t["w13"].xpu_fused_moe = True
        k = XpuFusedMoe(w13=t["w13"], w13_scales=t.get("w13_scale"), w13_bias=None,
                        w2=t["w2"], w2_scales=t.get("w2_scale"), w2_bias=None,
                        n_experts_per_token=moe.top_k, activation="situ",
                        num_experts=moe.num_experts, ep_rank=moe.ep_rank, ep_size=moe.ep_size,
                        activation_situ_beta=moe.gate_cap,
                        activation_situ_linear_beta=moe.up_cap)
        setattr(moe, attr, k)
    return k


def dense_format() -> str:
    """VLLM_INKLING2_DENSE=bf16 (default) | int8: the attention projections."""
    fmt = os.environ.get("VLLM_INKLING2_DENSE", "bf16").lower()
    assert fmt in ("bf16", "int8"), fmt
    return fmt


def head_format() -> str:
    """VLLM_INKLING2_HEAD=bf16 (default) | int8 | fp32: the output layer (fp32 = the
    config's head dtype, the weight cast every step)."""
    fmt = os.environ.get("VLLM_INKLING2_HEAD", "bf16").lower()
    assert fmt in ("bf16", "int8", "fp32"), fmt
    return fmt


def quant_rows_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(N, K) float -> int8 (N, K) and fp32 (N,) scales: symmetric per row, RTN."""
    q = torch.empty(w.shape, dtype=torch.int8, device=w.device)
    s = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
    step = max(1, (64 << 20) // (w.shape[1] * 4))
    for i in range(0, w.shape[0], step):
        blk = w[i:i + step].float()
        sc = (blk.abs().amax(1) / 127.0).clamp(min=1e-8)
        q[i:i + step] = torch.round(blk / sc[:, None]).clamp(-127, 127).to(torch.int8)
        s[i:i + step] = sc
    return q, s


def linear(x: torch.Tensor, w: torch.Tensor, w_scale: torch.Tensor | None = None,
           xq: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
    """x @ w.T: bf16, or W8A8 (int8 rows of `w` with fp32 `w_scale`; activations int8
    per token, from the producing kernel (`xq`: int8 rows, fp32 scales) or quantised
    here; oneDNN int8 GEMM, bf16 out)."""
    if w.dtype != torch.int8:
        return F.linear(x, w)
    if xq is None:
        from vllm import _custom_ops as vops

        q, sc, _ = vops.scaled_int8_quant(x.contiguous(), None, None, True)
        xq = (q, sc.reshape(-1).float())
    if _ONEDNN_INT8_MM:
        return torch.ops._xpu_C.int8_scaled_mm(xq[0], xq[1], w.t(), w_scale, x.dtype, None)
    # Kernels builds without our oneDNN int8 GEMM (the published vllm-xpu-kernels wheels):
    # the Triton W8A8 GEMM l35's own int8 linears fall back to.
    from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
        triton_scaled_mm)

    return triton_scaled_mm(xq[0], w.t(), scale_a=xq[1], scale_b=w_scale, out_dtype=x.dtype)


def _has_onednn_int8_mm() -> bool:
    try:
        return hasattr(torch.ops._xpu_C, "int8_scaled_mm")
    except (AttributeError, RuntimeError):
        return False


_ONEDNN_INT8_MM = _has_onednn_int8_mm()


def route_fused(x, weight, bias, top_k: int, route_scale: float):
    """Router: the fused Triton kernel on XPU, else the reference."""
    if BACKEND == "triton" and x.is_xpu:
        from .triton_glue import route as tri

        return tri(x, weight, bias, top_k, route_scale)
    return ref.route(x, weight, bias, top_k, route_scale)


def experts(moe, x: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    if BACKEND == "triton" and x.is_xpu and moe.store.fmt in ("bf16", "fp8", "mxfp8"):
        out = torch.empty_like(x)
        _fused_moe(moe).apply(out, x, weights, ids)
        return out
    if (BACKEND == "triton" and x.is_xpu and moe.prefill_store is not None
            and x.shape[0] >= PREFILL_EXPERT_MIN_TOKENS):
        out = torch.empty_like(x)
        _fused_moe(moe, prefill=True).apply(out, x, weights, ids)
        return out
    if BACKEND == "triton" and x.is_xpu and moe.store.fmt == "nvfp4":
        from . import moe_nvfp4

        t = moe.store.t
        if moe.ep_size > 1 and moe.expert_map is None:
            moe.expert_map = moe_nvfp4.expert_map(moe.num_experts, moe.ep_rank, moe.ep_size,
                                                  x.device)
        return moe_nvfp4.moe(x, weights, ids, t["w13_q"], t["w13_bscale"], t["w13_factor"],
                             t["w2_q"], t["w2_bscale"], t["w2_factor"], moe.gate_cap, moe.up_cap,
                             expert_map=moe.expert_map)
    assert moe.ep_size == 1, "reference experts: no EP"
    return ref.moe_experts(x, weights, ids, moe.expert_weights, moe.num_experts,
                           moe.gate_cap, moe.up_cap)
