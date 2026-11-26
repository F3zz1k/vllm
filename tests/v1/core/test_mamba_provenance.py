# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mamba state provenance ledger (B70_MAMBA_PROVENANCE).

The real scheduler drives the state-restore shadow of the V2 runner's Mamba
path (`test_mamba_align_state_restore.py`), which feeds the ledger the same
tensors the model state's hooks hand it: the align pre-copy's inputs, the
aligned state indices of the forward, the boundary postprocess's inputs,
and the scheduler output. The ledger must stay silent wherever the shadow's
content-addressed check passes, and fire on the negative controls (a
dropped pre-copy) at the same step and row as that check. With the switch
off nothing is built and the scheduler's outputs are unchanged.
"""

import time

import numpy as np
import pytest
import torch

from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.core.sched import mamba_provenance as sched_pv
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.worker import mamba_provenance as pv_mod
from vllm.v1.worker.mamba_provenance import GroupInfo, MambaProvenance

from .test_mamba_align_state_restore import BLOCK, CASES, _run

pytestmark = pytest.mark.cpu_test


def _ledger(scheduler, runner):
    cfg = scheduler.kv_cache_config
    return MambaProvenance(
        [GroupInfo(gid, temporal=True, conv=True) for gid in runner.mamba_gids],
        runner.block_size,
        {gid: g.block_size for gid, g in enumerate(cfg.kv_cache_groups)},
        cfg.num_blocks,
        runner.num_spec,
        armed=True,
    )


def _report(pv: MambaProvenance) -> str:
    c = pv.counters
    return (
        f"reads {c['reads']} hit_reads {c['hit_reads']} cross_ok "
        f"{c['cross_request_ok']} unverified {c['cross_request_unverified']} "
        f"precopy {c['precopy_copies']} post {c['post_copies']} cow "
        f"{c['cow_copies']} skips fresh {c['precopy_skip_fresh']} same "
        f"{c['precopy_skip_same_block']} dst<=0 {c['precopy_skip_dst_le0']} "
        f"src<=0 {c['precopy_skip_src_le0']} reading "
        f"{c['precopy_skip_dst_le0_reading'] + c['precopy_skip_src_le0_reading']} "
        f"mismatches {pv.mismatch_kinds}"
    )


# ---------------------------------------------------------------- positive


@pytest.mark.parametrize("async_scheduling,num_spec,seed,num_blocks", CASES)
def test_ledger_silent_on_real_path(
    monkeypatch, async_scheduling, num_spec, seed, num_blocks
):
    monkeypatch.setenv("B70_MAMBA_PROVENANCE", "1")
    runner = _run(
        seed, num_spec, async_scheduling, num_blocks=num_blocks, make_ledger=_ledger
    )
    pv = runner.pv
    pv.flush()
    assert not runner.errors, "\n".join(runner.errors[:5])
    assert not pv.mismatches, list(pv.mismatches)[:5]
    assert pv.counters["hit_reads"] >= (5 if num_blocks < 200 else 20), _report(pv)
    # Cross-request hits are verified by chain hash, not waved through.
    assert pv.counters["cross_request_ok"] > 0, _report(pv)
    assert pv.counters["prearm_unverified"] == 0, _report(pv)
    print(f"seed {seed} spec {num_spec} blocks {num_blocks}: {_report(pv)}")


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("num_spec", [0, 3, 7])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_ledger_silent_fine_grained(monkeypatch, async_scheduling, num_spec, seed):
    """Hits inside a Mamba block restore through copy-on-write."""
    monkeypatch.setenv("B70_MAMBA_PROVENANCE", "1")
    runner = _run(
        seed, num_spec, async_scheduling, mamba_block=4 * BLOCK, make_ledger=_ledger
    )
    pv = runner.pv
    pv.flush()
    assert not runner.errors, "\n".join(runner.errors[:5])
    assert not pv.mismatches, list(pv.mismatches)[:5]
    assert pv.counters["hit_reads"] >= 10, _report(pv)
    print(f"seed {seed} spec {num_spec} fine: {_report(pv)}")


# ---------------------------------------------------------------- negative


@pytest.mark.parametrize("skip", ["all", "hits"])
@pytest.mark.parametrize("num_spec", [0, 3])
@pytest.mark.parametrize("async_scheduling", [False, True])
def test_ledger_fires_on_dropped_precopy(monkeypatch, async_scheduling, num_spec, skip):
    monkeypatch.setenv("B70_MAMBA_PROVENANCE", "1")
    runner = _run(
        0,
        num_spec,
        async_scheduling,
        num_blocks=120,
        skip_precopy=skip,
        make_ledger=_ledger,
    )
    pv = runner.pv
    pv.flush()
    assert runner.errors, "the shadow's own check must fire"
    assert pv.mismatches, "the ledger missed a dropped pre-copy"
    first = pv.mismatches[0]
    shadow_first = runner.errors[0]
    print(f"ledger: {first}\nshadow: {shadow_first}")
    shadow_reader = shadow_first.split(": ")[1].split(" ")[0]
    # The same row the shadow's content check flags first, and nothing before.
    assert first["reader"] == shadow_reader, (first, shadow_first)
    assert first["pos"] == int(shadow_first.split(" at ")[1].split(" ")[0])
    assert first["kind"] in ("allocated", "position", "chain", "unwritten")
    if skip == "hits":
        assert first["reader"] in runner.hit_rids


# ---------------------------------------------------------------- off parity


def test_off_builds_nothing(monkeypatch):
    monkeypatch.delenv("B70_MAMBA_PROVENANCE", raising=False)
    assert sched_pv.provenance_mode() == "off"
    assert sched_pv.make_shipper(16) is None

    def boom(*a, **k):
        raise AssertionError("a ledger was built with the switch off")

    monkeypatch.setattr(pv_mod, "MambaProvenance", boom)
    assert pv_mod.build_provenance(None, None, 0) is None
    assert SchedulerOutput.make_empty().mamba_provenance is None
    for value in ("0", "off", "false", ""):
        monkeypatch.setenv("B70_MAMBA_PROVENANCE", value)
        assert sched_pv.make_shipper(16) is None


@pytest.mark.parametrize("async_scheduling,num_spec", [(False, 3), (True, 7)])
def test_off_parity_scheduler_and_runner(monkeypatch, async_scheduling, num_spec):
    """Switch off vs on with the ledger armed: the same schedule, the same
    tokens, the same state bytes; off carries no provenance in any output."""
    seen: list = []

    def run(mode):
        if mode is None:
            monkeypatch.delenv("B70_MAMBA_PROVENANCE", raising=False)
        else:
            monkeypatch.setenv("B70_MAMBA_PROVENANCE", mode)
        outs: list = []
        import vllm.v1.core.sched.scheduler as sched_mod

        orig = sched_mod.Scheduler.schedule

        def spy(self, *a, **k):
            out = orig(self, *a, **k)
            outs.append(
                (
                    dict(out.num_scheduled_tokens),
                    sorted(out.finished_req_ids),
                    [(r.req_id, r.num_computed_tokens) for r in out.scheduled_new_reqs],
                    out.mamba_provenance is None,
                )
            )
            return out

        monkeypatch.setattr(sched_mod.Scheduler, "schedule", spy)
        runner = _run(
            1,
            num_spec,
            async_scheduling,
            num_blocks=120,
            steps=300,
            make_ledger=_ledger if mode else None,
        )
        monkeypatch.setattr(sched_mod.Scheduler, "schedule", orig)
        seen.append(outs)
        tokens = {rid: list(r.tokens) for rid, r in runner.reqs.items()}
        return outs, runner.state.clone(), tokens, runner.hits

    off = run(None)
    on = run("1")
    assert all(o[3] for o in off[0]), "provenance shipped with the switch off"
    assert not any(o[3] for o in on[0])
    strip = lambda outs: [o[:3] for o in outs]  # noqa: E731
    assert strip(off[0]) == strip(on[0])
    assert torch.equal(off[1], on[1])
    assert off[2] == on[2] and off[3] == on[3]


# ---------------------------------------------------------------- units


def _unit_ledger(num_spec=0, conv=True, temporal=True, block=4):
    return MambaProvenance(
        [GroupInfo(1, temporal=temporal, conv=conv)],
        block,
        {0: block, 1: block},
        64,
        num_spec,
        armed=True,
    )


class _Slots(dict):
    """Request slots, handed out in order of first use."""

    def __missing__(self, key):
        self[key] = len(self)
        return self[key]

    def __contains__(self, key):
        return True


class _SO:
    """A scheduler output with only what the ledger reads."""

    def __init__(self, new=(), cached=(), zero=(), cow=(), update=None, gone=()):
        class R:
            pass

        self.scheduled_new_reqs = []
        for rid, computed, ids in new:
            r = R()
            r.req_id, r.num_computed_tokens, r.block_ids = rid, computed, ids
            self.scheduled_new_reqs.append(r)
        c = R()
        c.req_ids = [x[0] for x in cached]
        c.new_block_ids = [x[1] for x in cached]
        self.scheduled_cached_reqs = c
        self.finished_req_ids = set(gone)
        self.new_block_ids_to_zero = list(zero)
        self.kv_cache_block_copies = [
            type("C", (), {"src_block_id": s, "dst_block_id": d})() for s, d in cow
        ]
        self.mamba_provenance = update


def _sched(pv, slots, **kw):
    pv.on_scheduler_output(_SO(**kw), slots)


def _pre(pv, slots, name, n, src, dst, bias=0, width=8):
    s = slots[name]

    def vec(v):
        return torch.tensor([v if i == s else 0 for i in range(width)])

    pv.snap_precopy(
        [name],
        torch.tensor([s], dtype=torch.int32),
        vec(n),
        vec(src),
        vec(dst),
        vec(bias),
    )


def _fwd(pv, rid, n, q, blocks, spec=False, na=1):
    pv.snap_forward(
        [rid],
        torch.tensor([n + q]),
        np.array([q]),
        np.array([spec]) if spec else None,
        torch.tensor([na]) if spec else None,
        torch.tensor([[blocks]], dtype=torch.int32),
    )


def _upd(hashes, salts=None, hb=4):
    return sched_pv.MambaProvenanceUpdate(
        hb, {k: (0, v) for k, v in hashes.items()}, salts or {}
    )


def _kinds(pv):
    return [m["kind"] for m in pv.mismatches]


def test_unit_allocated_block_read_is_flagged():
    pv, slots = _unit_ledger(), _Slots()
    _sched(pv, slots, new=[("a", 0, [[], [5]])])
    _fwd(pv, "a", 0, 4, [5])
    _sched(pv, slots, cached=[("a", [[], [7]])])
    # Block 7 was never pre-copied into: reading it must fail.
    _fwd(pv, "a", 4, 1, [7])
    pv.flush()
    assert _kinds(pv) == ["allocated", "allocated"], list(pv.mismatches)


def test_unit_cross_request_chain_hash():
    pv, slots = _unit_ledger(), _Slots()
    _sched(pv, slots, new=[("w", 0, [[], [5]])], update=_upd({"w": [11, 22]}))
    _fwd(pv, "w", 0, 4, [5])  # w's state at 4 in block 5
    # r hits w's block at 4 with the same chain hash: verified.
    _sched(pv, slots, new=[("r", 4, [[], [5, 9]])], update=_upd({"r": [11, 33]}))
    _pre(pv, slots, "r", 4, 0, 1)
    _fwd(pv, "r", 4, 1, [9])
    pv.flush()
    # Both states (recurrent and convolution window) verified.
    assert not pv.mismatches and pv.counters["cross_request_ok"] == 2, list(
        pv.mismatches
    )
    assert pv.counters["hit_reads"] == 1
    # x lands on the same block with another chain (another salt): flagged.
    _sched(pv, slots, new=[("x", 4, [[], [5, 10]])], update=_upd({"x": [99]}, {"x": 1}))
    _pre(pv, slots, "x", 4, 0, 1)
    _fwd(pv, "x", 4, 1, [10])
    pv.flush()
    assert _kinds(pv) == ["chain", "chain"], list(pv.mismatches)
    assert "salts differ" in pv.mismatches[0]["detail"]


def test_unit_spec_precopy_conv_shift_and_skip_counters():
    pv, slots = _unit_ledger(num_spec=3), _Slots()
    _sched(pv, slots, new=[("a", 0, [[], [5, 6, 7, 8, 9]])])
    _fwd(pv, "a", 0, 4, [5, 6, 7, 8])  # prefill: state at 4 in block 5
    _pre(pv, slots, "a", 4, 0, 1)  # into the running block 6
    _fwd(pv, "a", 4, 4, [6, 7, 8, 9], spec=True, na=1)
    # 3 accepted: n = 7 in column 2; the pre-copy takes the recurrent state
    # from column 1 + 2 and the conv window from column 1 shifted by 2.
    _pre(pv, slots, "a", 7, 1, 2, bias=2)
    _fwd(pv, "a", 7, 4, [7, 8, 9, 0], spec=True, na=1)
    pv.flush()
    assert not pv.mismatches, list(pv.mismatches)
    assert pv.counters["writes_to_null"] == 1  # slot 3 of the last step
    # A pre-copy into a column that names no block is a counted skip.
    _pre(pv, slots, "a", 8, 2, 6)
    pv.flush()
    assert pv.counters["precopy_skip_dst_le0_reading"] == 1


def test_unit_wrong_conv_offset_is_a_position_mismatch():
    pv, slots = _unit_ledger(num_spec=3, temporal=False), _Slots()
    _sched(pv, slots, new=[("a", 0, [[], [5, 6, 7, 8]])])
    _fwd(pv, "a", 0, 4, [5, 6, 7, 8])
    _pre(pv, slots, "a", 4, 0, 1)
    _fwd(pv, "a", 4, 2, [6, 7, 8, 0], spec=True, na=1)
    # 2 accepted -> n = 6 in the same block (offset 1); told 3 (offset 2).
    _fwd(pv, "a", 6, 2, [6, 7, 8, 0], spec=True, na=3)
    pv.flush()
    assert _kinds(pv) == ["position"], list(pv.mismatches)


def test_unit_dropped_precopy_reads_previous_owner():
    """LIFO reuse: b's fresh block held a's state; a skipped pre-copy must
    not pass as b's."""
    pv, slots = _unit_ledger(), _Slots()
    _sched(pv, slots, new=[("a", 0, [[], [5]])])
    _fwd(pv, "a", 0, 4, [5])
    _sched(pv, slots, gone=["a"], new=[("b", 0, [[], [6]])])
    _fwd(pv, "b", 0, 4, [6])
    _sched(pv, slots, cached=[("b", [[], [5]])])  # a's freed block, reused
    _fwd(pv, "b", 4, 1, [5])  # no pre-copy ran
    pv.flush()
    assert _kinds(pv)[:1] == ["allocated"], list(pv.mismatches)


def test_unit_zero_cow_and_resize():
    pv, slots = _unit_ledger(), _Slots()
    _sched(pv, slots, new=[("a", 0, [[], [5]])])
    _fwd(pv, "a", 0, 4, [5])
    _sched(pv, slots, cached=[("a", [[], [6]])], zero=[5], cow=[(5, 6)])
    pv.flush()
    assert pv.counters["zero_fills_state"] == 1 and pv.counters["cow_copies"] == 1
    _fwd(pv, "a", 4, 1, [6])  # the copy of a zeroed block
    pv.flush()
    assert _kinds(pv) == ["zeroed", "zeroed"], list(pv.mismatches)
    pv.on_resize(64, 6)  # block 6 (a's state at 5) is released
    pv.flush()
    assert pv.counters["resize_state_blocks"] == 1
    assert int(pv._tables[slots["a"]].ids.max()) < 6  # forget_block_ids_from
    pv.on_resize(6, 64)
    pv.flush()
    assert pv.st[10] == pv_mod.RELEASED


def test_unit_external_load_is_unverified_not_a_mismatch():
    """A prefix the KV connector loads (CPU offload tier) was written by the
    connector: its reads count as unverified."""
    pv, slots = _unit_ledger(), _Slots()
    upd = sched_pv.MambaProvenanceUpdate(4, external={"e": (4, 4)})
    _sched(pv, slots, new=[("e", 8, [[], [5, 6, 7]])], update=upd)
    _pre(pv, slots, "e", 8, 1, 2)
    _fwd(pv, "e", 8, 1, [7])
    pv.flush()
    assert not pv.mismatches, list(pv.mismatches)
    assert pv.counters["external_loads"] == 1
    assert pv.counters["external_unverified"] == 2


def test_unit_prefill_checkpoint_is_a_write_a_hit_can_verify():
    """With prefill checkpoints (VLLM_XPU_GDN_PREFILL_CHECKPOINTS) the kernel
    stores the state at the checkpoint offset into column cdiv(seq, B) - 2;
    a later hit there reads that state."""
    from types import SimpleNamespace

    pv, slots = _unit_ledger(), _Slots()
    _sched(pv, slots, new=[("a", 0, [[], [5, 6, 7]])], update=_upd({"a": [11, 22]}))
    md = SimpleNamespace(checkpoint=SimpleNamespace(offsets=[8]))
    pv.snap_forward(
        ["a"],
        torch.tensor([10]),
        np.array([10]),
        None,
        None,
        torch.tensor([[[7]]], dtype=torch.int32),
        [md],
    )
    _sched(pv, slots, new=[("r", 8, [[], [5, 6, 9]])], update=_upd({"r": [11, 22]}))
    _pre(pv, slots, "r", 8, 1, 2)
    _fwd(pv, "r", 8, 1, [9])
    pv.flush()
    assert not pv.mismatches, list(pv.mismatches)
    assert pv.counters["checkpoint_writes"] == 1
    assert pv.counters["cross_request_ok"] == 2


def test_unit_handoff_check_reads_the_metadata():
    pv, slots = _unit_ledger(num_spec=1), _Slots()
    _sched(pv, slots, new=[("a", 0, [[], [5, 6]]), ("b", 0, [[], [7, 8]])])
    aligned = torch.tensor([[[5, 6], [7, 8]]], dtype=torch.int32)

    def md(spec_idx, non_idx):
        return GDNAttentionMetadata(
            num_prefills=1,
            num_prefill_tokens=4,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=1,
            num_spec_decode_tokens=2,
            num_actual_tokens=6,
            spec_state_indices_tensor=torch.tensor(spec_idx, dtype=torch.int32),
            non_spec_state_indices_tensor=torch.tensor(non_idx, dtype=torch.int32),
            spec_sequence_masks=torch.tensor([True, False]),
            num_accepted_tokens=torch.tensor([1]),
            has_initial_state=torch.tensor([False]),
        )

    def step(m):
        pv.snap_forward(
            ["a", "b"],
            torch.tensor([6, 4]),
            np.array([2, 4]),
            np.array([True, False]),
            torch.tensor([1, 1]),
            aligned,
            [m],
        )
        pv.flush()

    def handoffs():
        return [m for m in pv.mismatches if m["kind"] == "handoff"]

    step(md([[5, 6]], [7]))
    assert not handoffs() and pv.counters["handoff_checks"] == 1
    step(md([[5, 6]], [8]))
    assert len(handoffs()) == 1, list(pv.mismatches)
    assert "non_spec_state_indices_tensor" in handoffs()[0]["detail"]


def test_shipper_ships_increments_and_finished():
    class Req:
        def __init__(self, rid, hashes, salt=None):
            self.request_id, self.block_hashes, self.cache_salt = rid, hashes, salt

    s = sched_pv.MambaProvenanceShipper(16)
    a = Req("a", [b"\x01" * 32, b"\x02" * 32], "s0")
    out = s.collect({"a": a})
    assert out.hashes["a"][0] == 0 and len(out.hashes["a"][1]) == 2
    assert out.salts["a"] == sched_pv.salt_tag("s0")
    assert not s.collect({"a": a}).hashes  # nothing new
    a.block_hashes.append(b"\x03" * 32)
    out = s.collect({"a": a})
    assert out.hashes["a"] == (2, [sched_pv.hash_to_int(b"\x03" * 32)])
    a.block_hashes.append(b"\x04" * 32)
    s.on_finished(a)
    out = s.collect({})
    assert out.hashes["a"][0] == 3
    b = Req("b", [b"\x05" * 32])
    s.collect({"b": b})
    b.block_hashes[:] = [b"\x06" * 32]  # truncated and recomputed
    assert s.collect({"b": b}).hashes["b"][0] == 0


# ---------------------------------------------------------------- cost


def test_overhead_bound_cpu():
    """Host cost per armed step on x2's shape: 16 rows, K = 7, 37 Mamba
    groups (36 with both states, one conv-only), every row crossing a block
    (the pre-copy's worst case), every read checked."""
    K, rows, B = 7, 16, 1472
    G = 37
    groups = [GroupInfo(1 + g, True, True) for g in range(G - 1)]
    groups.append(GroupInfo(G, False, True))
    cols = 28 + K + 2
    nblk = 1 + G * rows * cols
    pv = MambaProvenance(groups, B, {g: B for g in range(G + 1)}, nblk, K, armed=True)
    slots = _Slots()
    names = [f"chatcmpl-{i:016x}" for i in range(rows)]
    ids = {
        (g, i): list(range(1 + (g * rows + i) * cols, 1 + (g * rows + i + 1) * cols))
        for g in range(G)
        for i in range(rows)
    }
    upd = sched_pv.MambaProvenanceUpdate(
        B, {n: (0, list(range(28))) for n in names}, {n: 0 for n in names}
    )
    _sched(
        pv,
        slots,
        new=[
            (n, 0, [[]] + [ids[(g, i)] for g in range(G)]) for i, n in enumerate(names)
        ],
        update=upd,
    )
    idx = torch.tensor([slots[n] for n in names], dtype=torch.int32)
    dst = torch.full((32,), 27, dtype=torch.int32)
    aligned = torch.tensor(
        [[ids[(g, i)][27 : 27 + K + 1] for i in range(rows)] for g in range(G)],
        dtype=torch.int32,
    )
    q = np.full(rows, K + 1)
    spec = np.ones(rows, dtype=bool)
    na = torch.full((rows,), 1)
    n0 = 39800  # column 27 holds positions 39,745..41,216

    def decode(k, upto=rows):
        seq = torch.full((rows,), n0 + k + K + 1)
        pv.snap_forward(
            names[:upto],
            seq[:upto],
            q[:upto],
            spec[:upto],
            na[:upto],
            aligned[:, :upto],
        )

    decode(-1)  # first writes (its reads find nothing written yet)
    pv.flush()
    pv.mismatches.clear()
    pv.mismatch_kinds.clear()
    iters = 50
    t0 = time.perf_counter()
    for k in range(iters):
        # One accepted token per step: every read finds its own state.
        _sched(pv, slots, cached=[(nm, None) for nm in names])
        pv.snap_precopy(names, idx, dst, dst, dst, dst * 0)  # no boundary
        decode(k)
        pv.snap_postprocess(
            rows,
            idx,
            torch.ones(32, dtype=torch.int32),
            dst,
            torch.full((32,), n0 + k + 1),
        )
    pv.flush()
    per_step_ms = (time.perf_counter() - t0) / iters * 1e3
    assert not pv.mismatches, list(pv.mismatches)[:3]
    t0 = time.perf_counter()
    for k in range(iters):
        decode(iters + k, upto=1)
    pv.flush()
    one_ms = (time.perf_counter() - t0) / iters * 1e3
    t0 = time.perf_counter()
    for _ in range(iters):
        # Every row crosses a block: the pre-copy's worst case.
        pv.snap_precopy(names, idx, dst, dst - 1, dst, dst * 0)
    pv.flush()
    precopy_ms = (time.perf_counter() - t0) / iters * 1e3
    mem = pv.st.nbytes + sum(getattr(pv, f).nbytes for f, _ in pv._FIELDS)
    print(
        f"armed host cost: {per_step_ms:.2f} ms/step at {rows} rows K={K}, "
        f"{G} Mamba groups ({pv.counters['reads']} group reads checked); "
        f"+{precopy_ms:.2f} ms on a step where every row crosses a block; "
        f"ledger {mem / nblk:.0f} B/block"
    )
    print(f"one-row step (one read checked in every group): {one_ms:.3f} ms")

    class Req:
        def __init__(self, rid, k):
            self.request_id = rid
            self.block_hashes = [bytes([i % 256]) * 32 for i in range(k)]
            self.cache_salt = None

    s = sched_pv.MambaProvenanceShipper(B)
    reqs = {f"r{i}": Req(f"r{i}", 180) for i in range(16)}
    t0 = time.perf_counter()
    s.collect(reqs)
    first_ms = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter()
    for _ in range(200):
        s.collect(reqs)
    steady_us = (time.perf_counter() - t0) / 200 * 1e6
    print(
        f"scheduler: first ship of 16 x 180 hashes (262K tokens / 1472) "
        f"{first_ms:.2f} ms, then {steady_us:.1f} us/step"
    )
    assert per_step_ms < 100
