# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B70_GRAPH_KV_SPLITS on CPU: the split-K count the XPU FA wrapper hands
vllm-xpu-kernels for paged decode while an XPU graph is captured.

Without a count the kernels pick it on the host from max_seqlen_k
(flash_api.cpp get_num_splits). Under FULL graph capture that is the capture
batch's max_seqlen_k (max_model_len), and every replay keeps the count, at
every real context. With the switch on, captured decode (one query token)
and spec-decode verify rows (causal, 1 < q <= the kernels'
_SPEC_DECODE_MAX_QLEN, which the kernels run as one decode query per row)
take min(32, Xe cores // (rows * KV heads)), independent of context; rows
are sequences at q = 1 and query rows (padding included) for verify rows.
Eager calls, larger row counts, windows and non-route batches keep the
kernel's pick; an explicit caller count wins; the switch off changes
nothing. `get_num_splits` below mirrors the C++ heuristic for the untuned
(Xe2, INT8 KV) case so the captured and eager counts can be compared."""

import importlib
import os
import sys
import types

import pytest
import torch

XE_CORES = 32
BLOCK = 64
MAX_MODEL_LEN = 262144
CONTEXTS = (2048, 8192, 32768)


@pytest.fixture(scope="module")
def _loaded():
    """vllm._xpu_ops imported once over stand-ins of the kernels' modules (it
    registers custom ops at import, so it cannot import twice)."""
    fai = types.ModuleType("vllm_xpu_kernels.flash_attn_interface")
    fai.flash_attn_varlen_func = lambda **kwargs: kwargs["out"]
    fai.SPEC_DECODE_META_CACHE = True
    rotary = types.ModuleType("vllm_xpu_kernels.rotary")
    rotary.apply_rotary_emb = lambda *a, **k: None
    pkg = types.ModuleType("vllm_xpu_kernels")
    pkg.flash_attn_interface = fai
    pkg.rotary = rotary
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, "vllm_xpu_kernels", pkg)
        mp.setitem(sys.modules, "vllm_xpu_kernels.flash_attn_interface", fai)
        mp.setitem(sys.modules, "vllm_xpu_kernels.rotary", rotary)
        module = sys.modules.get("vllm._xpu_ops") or importlib.import_module(
            "vllm._xpu_ops"
        )
        yield module


@pytest.fixture
def ops(_loaded, monkeypatch):
    """The module with the switch on, a capture in progress, 32 Xe cores, a
    kernels build whose spec-decode route takes num_splits_kv, and a
    recorder in place of the kernels' entry."""
    calls = []
    fai = types.ModuleType("vllm_xpu_kernels.flash_attn_interface")
    fai._SPEC_DECODE_MAX_QLEN = 16
    fai.SPEC_DECODE_NUM_SPLITS = True
    pkg = types.ModuleType("vllm_xpu_kernels")
    pkg.flash_attn_interface = fai
    monkeypatch.setitem(sys.modules, "vllm_xpu_kernels", pkg)
    monkeypatch.setitem(sys.modules, "vllm_xpu_kernels.flash_attn_interface", fai)

    def record(**kwargs):
        calls.append(kwargs)
        return kwargs["out"]

    monkeypatch.setattr(_loaded, "flash_attn_varlen_func", record)
    monkeypatch.setattr(_loaded, "_B70_GRAPH_KV_SPLITS", True)
    monkeypatch.setattr(_loaded, "_xpu_stream_capturing", lambda: True)
    monkeypatch.setattr(_loaded, "_xpu_num_xe_cores", lambda device: XE_CORES)
    monkeypatch.setenv("VLLM_XPU_ATTN_META_ONCE", "0")
    return types.SimpleNamespace(m=_loaded, fai=fai, calls=calls)


def _call(m, seqs, q_len, hkv, max_seqlen_k, pad=0, **kw):
    """One wrapper call for `seqs` sequences of `q_len` query tokens each
    (plus `pad` padding rows, as a captured batch has); the recorder keeps
    the num_splits_kv the kernels received."""
    cu = torch.arange(0, seqs * q_len + 1, q_len, dtype=torch.int32)
    q = torch.zeros(seqs * q_len + pad, 6 * hkv, 8)
    kv = torch.zeros(4, BLOCK, hkv, 8)
    kw.setdefault("causal", True)
    m.xpu_ops.flash_attn_varlen_func(
        q,
        kv,
        kv,
        cu_seqlens_q=cu,
        max_seqlen_q=q_len,
        max_seqlen_k=max_seqlen_k,
        out=torch.empty_like(q),
        block_table=torch.zeros(seqs, 4, dtype=torch.int32),
        seqused_k=torch.full((seqs,), max_seqlen_k, dtype=torch.int32),
        **kw,
    )


def _got(o):
    return o.calls[-1]["num_splits_kv"]


def get_num_splits(batch, heads_q, heads_kv, max_seqlen_k, block_size=BLOCK):
    """flash_api.cpp get_num_splits, untuned branch (Xe2, INT8 KV)."""
    if block_size % 64 == 0:
        kv_tile, sg_per_wg, cap = 64, 4, 64
    elif block_size == 32:
        kv_tile, sg_per_wg, cap = 32, 2, 32
    else:
        kv_tile, sg_per_wg, cap = 16, 1, 16
    kv_tiles = (max_seqlen_k + kv_tile - 1) // kv_tile
    if kv_tiles < 16:
        return 1
    slots = XE_CORES * 4 // sg_per_wg
    wgs = batch * heads_kv
    if wgs >= slots and kv_tiles < 64:
        return 1
    splits = max(max(1, (4 * slots + wgs - 1) // wgs), max(1, kv_tiles // 12))
    splits = min(splits, max(2, 128 * XE_CORES // max(1, batch * heads_q)))
    return max(1, min(splits, max(1, kv_tiles // 4), 32, cap))


def _pick(rows, hkv):
    wgs = rows * hkv
    return None if wgs > XE_CORES else min(32, XE_CORES // wgs)


@pytest.mark.parametrize("hkv", [1, 2, 4])
@pytest.mark.parametrize("seqs", [1, 2, 3, 4, 8, 16, 33])
def test_decode_rows(ops, seqs, hkv):
    """One query token: one row per sequence, as before the widening."""
    for ctx in (*CONTEXTS, MAX_MODEL_LEN):
        _call(ops.m, seqs, 1, hkv, ctx)
        assert _got(ops) == _pick(seqs, hkv), (seqs, hkv, ctx)


@pytest.mark.parametrize("hkv", [1, 2])
@pytest.mark.parametrize("q_len", [2, 5, 8, 16])
@pytest.mark.parametrize("seqs", [1, 2, 3, 4, 5])
def test_verify_rows(ops, seqs, q_len, hkv):
    """Verify rows, 1 < q <= 16: query rows count, context does not."""
    for ctx in (*CONTEXTS, MAX_MODEL_LEN):
        _call(ops.m, seqs, q_len, hkv, ctx)
        assert _got(ops) == _pick(seqs * q_len, hkv), (seqs, q_len, hkv, ctx)


def test_verify_padding_rows_count(ops):
    """A captured verify batch is padded to the capture size: q.size(0) rows."""
    _call(ops.m, 3, 8, 1, 8192, pad=8)  # 24 real rows + 8 padding = 32
    assert _got(ops) == 1
    _call(ops.m, 1, 5, 1, 8192, pad=3)  # 8 rows
    assert _got(ops) == 4


def test_x2_shapes(ops):
    """x2 (QFN at TP4: 1 KV head per rank, K = 7 so q = 8): c1..c4 get 4, 2,
    1, 1 splits at every context; c5 and up keep the kernel's pick. The
    kernel's own captured pick (at max_model_len) and its eager pick (at the
    real context) are tabulated for the comparison."""
    expect = {1: 4, 2: 2, 3: 1, 4: 1, 5: None, 16: None}
    rows = []
    for seqs, want in expect.items():
        for ctx in CONTEXTS:
            _call(ops.m, seqs, 8, 1, ctx)
            assert _got(ops) == want
            rows.append(
                (
                    seqs,
                    ctx,
                    get_num_splits(seqs * 8, 6, 1, MAX_MODEL_LEN),
                    get_num_splits(seqs * 8, 6, 1, ctx),
                    want,
                )
            )
    print("\nseqs ctx captured-kernel eager-kernel switch")
    for r in rows:
        print(*r)
    # the defect the switch addresses: at c1 the captured count is the
    # max_model_len one, not the one the real context would get
    assert get_num_splits(8, 6, 1, MAX_MODEL_LEN) == 32
    assert get_num_splits(8, 6, 1, 2048) == 8


def test_eager_keeps_kernel_pick(ops, monkeypatch):
    """Not capturing: the kernels pick from the real max_seqlen_k."""
    monkeypatch.setattr(ops.m, "_xpu_stream_capturing", lambda: False)
    for q_len in (1, 8):
        for ctx in CONTEXTS:
            _call(ops.m, 1, q_len, 1, ctx)
            assert _got(ops) is None


def test_switch_off_changes_nothing(ops, monkeypatch):
    monkeypatch.setattr(ops.m, "_B70_GRAPH_KV_SPLITS", False)
    for q_len in (1, 2, 8, 16):
        for seqs in (1, 4):
            for ctx in (*CONTEXTS, MAX_MODEL_LEN):
                _call(ops.m, seqs, q_len, 1, ctx)
                assert _got(ops) is None
    _call(ops.m, 1, 8, 1, 2048, num_splits=3)
    assert _got(ops) == 3


def test_switch_default_off():
    if "B70_GRAPH_KV_SPLITS" in os.environ:
        pytest.skip("B70_GRAPH_KV_SPLITS set in this environment")
    m = sys.modules.get("vllm._xpu_ops")
    if m is None:
        pytest.skip("vllm._xpu_ops not imported")
    assert m._B70_GRAPH_KV_SPLITS is False


def test_explicit_count_wins(ops):
    for q_len in (1, 8):
        _call(ops.m, 1, q_len, 1, 2048, num_splits=7)
        assert _got(ops) == 7


def test_outside_the_route(ops):
    """Verify-length batches the kernels do not send down their small-q route,
    and windows, keep the kernel's pick."""
    _call(ops.m, 1, 17, 1, 2048)  # above _SPEC_DECODE_MAX_QLEN
    assert _got(ops) is None
    _call(ops.m, 1, 8, 1, 2048, causal=False)
    assert _got(ops) is None
    _call(ops.m, 1, 8, 1, 2048, softcap=30.0)
    assert _got(ops) is None
    _call(ops.m, 1, 8, 1, 2048, return_softmax_lse=True)
    assert _got(ops) is None
    for q_len in (1, 8):
        _call(ops.m, 1, q_len, 1, 2048, window_size=[127, 0])
        assert _got(ops) is None


def test_kernels_without_route_count(ops):
    """A kernels build whose spec-decode route drops num_splits_kv: verify
    rows get none (so the boot line cannot claim a count that never reached
    the kernel); decode rows keep theirs."""
    del ops.fai.SPEC_DECODE_NUM_SPLITS
    _call(ops.m, 1, 8, 1, 2048)
    assert _got(ops) is None
    _call(ops.m, 1, 1, 1, 2048)
    assert _got(ops) == 32
