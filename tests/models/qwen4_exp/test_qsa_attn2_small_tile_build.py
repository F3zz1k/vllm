# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Offline build check of the QSA attn2 tile kernel at small BLOCK_M.

IGC 2.42.6 dies with a SIGFPE building the 1-D LSE store of
``_qsa_attn2_tile_kernel`` when the DPAS layout has ``repeatCount < 8``
(BLOCK_M 4 or 2) and the head mask folds to all-true (GROUP_SIZE ==
BLOCK_M), which is Qwen4 at TP4 (4 query heads per KV head). The kernel
stores the LSE as a masked [BLOCK_M, DC] tile in that case.

The test lowers the kernel to SPIR-V with an explicit target (no device is
touched) and, when an offline compiler is found, builds each SPIR-V for
``-device bmg``. It skips when Triton XPU or the offline compiler is absent.

Environment:
  VLLM_TEST_OCLOC               offline compiler command (shell-split; may be a
                                wrapper plus the binary). Default: ``ocloc`` on
                                PATH.
  VLLM_TEST_OCLOC_EXPECT_BASE   set to 1 to also assert that the unpatched
                                condition fails to build Qwen4 TP4.
"""

import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_SRC = (
    Path(__file__).resolve().parents[3]
    / "vllm"
    / "models"
    / "qwen4_exp"
    / "xpu"
    / "ops"
    / "qsa_attn2.py"
)

_PATCHED_COND = "if I8DOT >= 1 or BLOCK_M < 8:"
_BASE_COND = "if I8DOT >= 1:"

# Flash-Next TP4 (6 heads, tile 8), Qwen4 TP4 (4, tile 4), Qwen4 TP2 (8, 8):
# (name, GROUP_SIZE == query heads per rank with one KV head, BLOCK_M).
_SHAPES = [
    ("flashnext_tp4", 6, 8),
    ("qwen4_tp4", 4, 4),
    ("qwen4_tp2", 8, 8),
]

# (name, q dtype, kv dtype, KV_PTH, I8DOT, BLOCK_N, num_warps, grf_mode)
_PATHS = [
    ("fp8", "fp8e4nv", "fp8e4nv", False, 0, 32, 1, "256"),
    ("bf16", "bf16", "bf16", False, 0, 32, 1, "256"),
    ("pth", "bf16", "i8", True, 0, 32, 1, "256"),
]

# Arrangement of a BMG (B70-class) device as Triton's XPU driver reports it.
_ARCH = {
    "architecture": 21483225088,
    "device_id": 57891,
    "driver_version": "1.18.40196+8",
    "gpu_eu_count": 256,
    "gpu_subslice_count": 32,
    "has_atomic64": True,
    "has_bfloat16_conversions": True,
    "has_fp16": True,
    "has_fp64": True,
    "has_subgroup_2d_block_io": True,
    "has_subgroup_matrix_multiply_accumulate": True,
    "has_subgroup_matrix_multiply_accumulate_tensor_float32": False,
    "is_integrated_gpu": False,
    "last_level_cache_size": 25165824,
    "local_mem_size": 131072,
    "max_compute_units": 256,
    "max_num_sub_groups": 64,
    "max_work_group_size": 1024,
    "memory_bus_width": 64,
    "memory_clock_rate": 19000,
    "name": "Intel(R) Arc(TM) Pro B70 Graphics",
    "platform_name": "Intel(R) oneAPI Unified Runtime over Level-Zero V2",
    "sub_group_sizes": [16, 32],
    "total_memory": 34242297856,
    "type": "gpu",
    "vendor": "Intel(R) Corporation",
    "version": "20.2.0",
    "has_2d_block_io": True,
    "has_bfloat16_conversion": True,
    "__intel_already_queried_extensions__": True,
    "core_clock_rate": 2800000,
    "arch": "bmg",
}

# Launch constants of a Qwen4 attention launch.
_TOPK, _PAGE_SIZE, _PAGE_TABLE_WIDTH, _HEAD_DIM = 2051, 1088, 242, 256

_DIV16 = (
    "q_ptr k_cache_ptr v_cache_ptr indices_ptr block_table_ptr "
    "token_to_req_ptr partial_output_ptr partial_lse_ptr stride_q_row "
    "stride_q_head stride_k_block stride_k_token stride_k_head "
    "stride_v_block stride_v_token stride_v_head stride_ks_block "
    "stride_ks_token stride_ks_head stride_vs_block stride_vs_token "
    "stride_vs_head stride_qs_row"
).split()


def _ocloc_cmd():
    env = os.environ.get("VLLM_TEST_OCLOC")
    if env:
        return shlex.split(env)
    found = shutil.which("ocloc")
    return [found] if found else None


@pytest.fixture(scope="module")
def triton_xpu():
    triton = pytest.importorskip("triton")
    pytest.importorskip("triton.compiler")
    from triton.backends import backends

    # The Intel backend registers as "intel" (target string "xpu").
    if not ({"intel", "xpu"} & set(backends)):
        pytest.skip("Triton XPU backend not available")
    return triton


@pytest.fixture(scope="module")
def ocloc():
    cmd = _ocloc_cmd()
    if cmd is None:
        pytest.skip("offline compiler not found (set VLLM_TEST_OCLOC)")
    return cmd


def _load_kernel(triton_xpu, workdir: Path, patched: bool):
    """Write the tile kernel out as its own module and import it."""
    text = _SRC.read_text()
    start = text.index("@triton.jit\ndef _attn2_dequant")
    end = text.index(
        '@triton.jit(do_not_specialize=["num_rows"])\n'
        "def _qsa_attn2_merge_kernel"
    )
    body = text[start:end]
    if not patched:
        # Re-create the pre-fix store condition.
        assert _PATCHED_COND in body, "patched store condition not found"
        body = body.replace(_PATCHED_COND, _BASE_COND)
    mod_name = "_attn2_tile_" + ("patched" if patched else "base")
    (workdir / f"{mod_name}.py").write_text(
        "import triton\nimport triton.language as tl\n\n\n" + body
    )
    sys.path.insert(0, str(workdir))
    try:
        import importlib

        importlib.invalidate_caches()
        return importlib.import_module(mod_name).__dict__[
            "_qsa_attn2_tile_kernel"
        ]
    finally:
        sys.path.remove(str(workdir))


def _signature(q, kv, pth, i8dot):
    sig = {
        "q_ptr": "*" + q,
        "k_cache_ptr": "*" + kv,
        "v_cache_ptr": "*" + kv,
        "indices_ptr": "*i32",
        "block_table_ptr": "*i32",
        "token_to_req_ptr": "*i32",
        "partial_output_ptr": "*fp32",
        "partial_lse_ptr": "*fp32",
        "softmax_scale": "fp32",
        "output_scale": "fp32",
    }
    for n in (
        "stride_q_row stride_q_head stride_k_block stride_k_token "
        "stride_k_head stride_v_block stride_v_token stride_v_head "
        "stride_indices_row stride_table_req num_rows num_cache_blocks "
        "num_requests"
    ).split():
        sig[n] = "i32"
    for n in (
        "TOPK PAGE_SIZE PAGE_TABLE_WIDTH GROUP_SIZE HEAD_DIM "
        "NUM_QUERY_HEADS BLOCK_M BLOCK_N NUM_DCHUNK TILES_PER_PROG"
    ).split():
        sig[n] = "constexpr"
    sig["k_scale_ptr"] = "*fp32" if pth else "constexpr"
    sig["v_scale_ptr"] = "*fp32" if pth else "constexpr"
    for n in (
        "stride_ks_block stride_ks_token stride_ks_head stride_vs_block "
        "stride_vs_token stride_vs_head"
    ).split():
        sig[n] = "i32"
    sig["KV_PTH"] = "constexpr"
    sig["q_scale_ptr"] = "*fp32" if i8dot else "constexpr"
    sig["stride_qs_row"] = "i32"
    for n in "I8DOT ALIGN8 KV_ALIGN V_OFF".split():
        sig[n] = "constexpr"
    return sig


def _to_spirv(triton_xpu, kern, path, group, block_m, workdir: Path) -> Path:
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    _, qd, kvd, pth, i8, bn, nw, grf = path
    sig = _signature(qd, kvd, pth, i8)
    const = dict(
        TOPK=_TOPK,
        PAGE_SIZE=_PAGE_SIZE,
        PAGE_TABLE_WIDTH=_PAGE_TABLE_WIDTH,
        GROUP_SIZE=group,
        HEAD_DIM=_HEAD_DIM,
        NUM_QUERY_HEADS=group,
        BLOCK_M=block_m,
        BLOCK_N=bn,
        NUM_DCHUNK=8,
        TILES_PER_PROG=1,
        KV_PTH=pth,
        I8DOT=i8,
        ALIGN8=False,
        KV_ALIGN=8,
        V_OFF=0,
    )
    if not pth:
        const["k_scale_ptr"] = None
        const["v_scale_ptr"] = None
    if not i8:
        const["q_scale_ptr"] = None
    attrs = {
        (kern.arg_names.index(n),): [["tt.divisibility", 16]]
        for n in _DIV16
        if sig[n] != "constexpr"
    }
    ck = triton_xpu.compile(
        ASTSource(kern, sig, const, attrs),
        target=GPUTarget("xpu", dict(_ARCH), 32),
        options={"num_warps": nw, "num_stages": 1, "grf_mode": grf},
    )
    spv = workdir / "tile.spv"
    spv.write_bytes(ck.asm["spv"])
    flags = (ck.metadata.build_flags or "").strip()
    (workdir / "flags.json").write_text(json.dumps(flags))
    return spv


def _ocloc_build(ocloc, spv: Path, workdir: Path):
    flags = json.loads((workdir / "flags.json").read_text())
    cmd = ocloc + [
        "compile",
        "-file",
        str(spv),
        "-spirv_input",
        "-device",
        "bmg",
        "-output",
        str(workdir / "tile"),
        "-output_no_suffix",
    ]
    if flags:
        cmd += ["-options", flags]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    return r.returncode, r.stdout + r.stderr


@pytest.mark.parametrize("path", _PATHS, ids=[p[0] for p in _PATHS])
@pytest.mark.parametrize(
    "shape", _SHAPES, ids=[s[0] for s in _SHAPES]
)
def test_attn2_tile_builds(triton_xpu, ocloc, tmp_path, monkeypatch, shape, path):
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    _, group, block_m = shape
    kern = _load_kernel(triton_xpu, tmp_path, patched=True)
    spv = _to_spirv(triton_xpu, kern, path, group, block_m, tmp_path)
    rc, log = _ocloc_build(ocloc, spv, tmp_path)
    assert rc == 0 and "Build succeeded" in log, log[-2000:]


@pytest.mark.skipif(
    os.environ.get("VLLM_TEST_OCLOC_EXPECT_BASE") != "1",
    reason="set VLLM_TEST_OCLOC_EXPECT_BASE=1 to assert the unpatched failure",
)
def test_unpatched_condition_fails_qwen4_tp4(
    triton_xpu, ocloc, tmp_path, monkeypatch
):
    """Documents the compiler defect: without the BLOCK_M guard the BF16 path
    of Qwen4 TP4 (BLOCK_M 4) does not build. If this starts to build, the
    compiler fixed the defect and the guard can be reconsidered."""
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton-cache"))
    bf16 = next(p for p in _PATHS if p[0] == "bf16")
    kern = _load_kernel(triton_xpu, tmp_path, patched=False)
    spv = _to_spirv(triton_xpu, kern, bf16, 4, 4, tmp_path)
    rc, log = _ocloc_build(ocloc, spv, tmp_path)
    assert rc != 0 and "Build succeeded" not in log, (
        "unpatched Qwen4 TP4 tile unexpectedly built"
    )
