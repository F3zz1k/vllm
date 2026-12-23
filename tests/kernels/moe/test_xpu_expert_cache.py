# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The session-adaptive expert cache (--cpu-offload-expert-cache): planner, row
states and the swap protocol against a simulated compute queue on CPU, and the
real kernels on one card."""

import ctypes
import os
import random
import threading
import time
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.kernels.moe import test_xpu_expert_tiers as tt
from vllm.model_executor.layers.fused_moe import xpu_expert_cache as xc
from vllm.model_executor.layers.fused_moe import xpu_expert_tiers as xt
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts import xpu_moe
from vllm.model_executor.offloader.expert_tier_map import RowAllocator

GARBAGE = 0xA5


# -- the planner ---------------------------------------------------------------


def _planner(score, fast, half_life=64.0):
    planner = xc.SwapPlanner(*np.shape(score), half_life)
    planner.add(np.asarray(score))
    fast = np.asarray(fast, dtype=bool)
    return planner, fast, np.zeros_like(fast)


def test_a_count_weighs_half_after_the_half_life():
    planner = xc.SwapPlanner(1, 2, 8.0)
    planner.add(np.array([[4, 0]]))
    for _ in range(8):
        planner.add(np.array([[0, 1]]))
    assert planner.score[0, 0] == pytest.approx(2.0, rel=1e-5)
    assert planner.score[0, 1] == pytest.approx(
        sum(0.5 ** (k / 8) for k in range(8)), rel=1e-5
    )


def test_one_swap_per_layer_hottest_against_coldest_largest_gain_first():
    planner, fast, busy = _planner(
        [[9, 1, 5, 7], [9, 0, 2, 20], [9, 8, 1, 0]], [[1, 1, 0, 0]] * 3
    )
    # layer 2's pinned experts are colder than its card ones: nothing to do
    assert planner.choose(fast, busy) == [(1, 3, 1), (0, 3, 1)]
    busy[1, 3] = busy[0, 1] = True  # in a swap already
    assert planner.choose(fast, busy) == [(1, 2, 1)]


def test_several_swaps_per_layer_pair_the_hottest_with_the_coldest():
    planner = xc.SwapPlanner(2, 6, 64.0, per_layer=2)
    planner.add(np.array([[1, 0, 5, 9, 7, 8], [9, 9, 9, 0, 8, 1]]))
    fast = np.array([[1, 1, 1, 0, 0, 0]] * 2, dtype=bool)
    busy = np.zeros_like(fast)
    # layer 0: 9 for 0, 8 for 1; never a third. layer 1: nothing gains
    assert planner.choose(fast, busy) == [(0, 3, 1), (0, 5, 0)]
    busy[0, [3, 1]] = True  # in a swap already: the next pairs
    assert planner.choose(fast, busy) == [(0, 5, 0), (0, 4, 2)]


def test_the_least_gain_is_a_setting():
    fast = np.array([[1, 0]], dtype=bool)
    for min_gain, swaps in ((3.0, [(0, 1, 0)]), (4.0, [])):
        planner = xc.SwapPlanner(1, 2, 64.0, min_gain=min_gain)
        planner.add(np.array([[0, 4]]))
        assert planner.choose(fast, np.zeros_like(fast)) == swaps


def test_near_equal_experts_do_not_trade_places():
    planner, fast, busy = _planner([[100, 110]], [[1, 0]])
    assert planner.choose(fast, busy) == []
    # steady loads with noise around one mean settle: no swap after the start
    rng = np.random.default_rng(0)
    planner = xc.SwapPlanner(4, 32, 64.0)
    fast = np.zeros((4, 32), dtype=bool)
    fast[:, :16] = True
    late = 0
    for step in range(1000):
        planner.add(rng.poisson(1.0, (4, 32)))
        for layer, hot, cold in planner.choose(fast, np.zeros_like(fast)):
            fast[layer, [hot, cold]] = True, False
            late += step >= 200
    assert late < 0.05 * 800 * 4


# -- the rows ------------------------------------------------------------------


def test_rows_wait_for_the_event_and_spares_bound_the_swaps():
    done: set[str] = set()
    rows = xc.CacheRows(1, 6, 3, 2, done.__contains__)
    a, b = rows.begin(0, 3, 0, 1), rows.begin(0, 4, 1, 1)
    assert a is not None and b is not None
    assert {a.card_row, b.card_row} == {a.host_row, b.host_row} == {3, 4}
    assert rows.begin(0, 5, 2, 1) is None  # no spare row; nothing was taken
    assert not rows.busy[0, [5, 2]].any()
    before = rows.fast
    left = rows.finish([a])
    assert left == [(0, 0, 0)]  # slot 0's card row and slot 3's host row
    assert before[0, 0] and not rows.fast[0, 0] and rows.fast[0, 3]
    rows.release(left, "flip a")
    assert rows.begin(0, 5, 2, 2) is None  # steps before the flip still read them
    done.add("flip a")
    c = rows.begin(0, 5, 2, 2)
    assert c is not None and (c.card_row, c.host_row) == (0, 0)
    fast_map, slow_map = rows.maps(0, np.array([7, 1, 2, 3, 4, 5]), 8)
    assert fast_map.tolist() == [-1, 1, 2, a.card_row, -1, -1, -1, -1]
    assert slow_map.tolist() == [-1, -1, -1, -1, 1, 2, -1, a.host_row]


def test_an_abandoned_swap_gives_its_rows_back_and_frees_only_movable_slots():
    rows = xc.CacheRows(1, 4, 2, 1, lambda event: False)
    swap = rows.begin(0, 2, 0, 1)
    rows.abandon(swap, [swap.cold])
    assert rows.busy[0].tolist() == [False, False, True, False]
    again = rows.begin(0, 3, 0, 2)
    assert (again.card_row, again.host_row) == (swap.card_row, swap.host_row)


# -- the checksum --------------------------------------------------------------


def test_the_checksum_sees_flipped_bits_and_exchanged_blocks():
    gen = torch.Generator().manual_seed(0)
    parts = [
        torch.randint(0, 256, (3, n), dtype=torch.uint8, generator=gen)
        for n in (3 * 4096 + 64, 128)
    ]
    want = xc.row_checksums(parts)
    assert want.shape == (3,) and len(set(want.tolist())) == 3
    assert torch.equal(xc.row_checksums([p[1:2] for p in parts]), want[1:2])
    for part, at in ((0, 0), (0, 4097), (0, 3 * 4096 + 63), (1, 100)):
        for bit in (1, 128):
            parts[part][1, at] ^= bit
            got = xc.row_checksums(parts)
            assert (got != want).tolist() == [False, True, False]
            parts[part][1, at] ^= bit
    row = parts[0][2]
    row[:8192] = torch.cat([row[4096:8192], row[:4096]])
    assert xc.row_checksums(parts)[2] != want[2]


# -- the protocol on a simulated device ----------------------------------------


class _Queue:
    """An in-order compute queue whose work runs when the test says so."""

    def __init__(self):
        self.work: deque = deque()
        self.steps = 0

    def put(self, fn, is_step=False) -> None:
        self.work.append((fn, is_step))
        self.steps += is_step

    def run(self, keep: int = 0) -> None:
        """Run the oldest work until ``keep`` steps are left (0: all of it)."""
        while self.work and (keep == 0 or self.steps > keep):
            fn, is_step = self.work.popleft()
            fn()
            self.steps -= is_step


class _Ops:
    """`TorchStreamOps` on a `_Queue`."""

    def __init__(self, compute: _Queue):
        self.compute = compute

    def compute_writes(self, dsts, values) -> None:
        for dst, row in zip(dsts, torch.from_numpy(np.array(values))):
            self.compute.put(lambda dst=dst, row=row: dst.copy_(row))

    def record_compute(self):
        event = SimpleNamespace(done=False)
        self.compute.put(lambda: setattr(event, "done", True))
        return event

    def done(self, event) -> bool:
        return event.done


class _Copies:
    """`l0copy.List` in host memory. ``fail``: calls that raise, by name."""

    def __init__(self):
        self.fail: set[str] = set()
        self.after = lambda: None  # runs when a batch has been copied

    def copy_async(self, dst, src, sizes, event) -> None:
        if "copy_async" in self.fail:
            raise RuntimeError("copy_async failed")
        for d, s, n in zip(dst, src, sizes):
            ctypes.memmove(d, s, n)

    def wait(self, event) -> None:
        if "wait" in self.fail:
            raise RuntimeError("wait failed")
        self.after()


class _Event:
    def record(self) -> None:
        pass

    def synchronize(self) -> None:
        pass

    def query(self) -> bool:
        return True


BYTES = (4096 + 64, 32)


def _tiers(options, layers=3, local=8, fast=4, num_global=16, first=8, seed=0):
    """Stand-ins for `ExpertTiers`: slot s is physical expert first + s."""
    rng = np.random.default_rng(seed)
    out = []
    for layer in range(layers):
        data = [
            torch.from_numpy(rng.integers(0, 256, (local, n), dtype=np.uint8))
            for n in BYTES
        ]
        card = [
            torch.zeros(fast + options.spare_rows, n, dtype=torch.uint8) for n in BYTES
        ]
        host = [
            torch.zeros(local - fast + options.spare_rows, n, dtype=torch.uint8)
            for n in BYTES
        ]
        for d, c, h in zip(data, card, host):
            c[:fast], h[: local - fast] = d[:fast], d[fast:]
        maps = xt._slot_maps({first + s: s for s in range(local)}, num_global, fast)
        out.append(
            SimpleNamespace(
                cache=options,
                num_local=local,
                num_fast=fast,
                num_slow=local - fast,
                num_global=num_global,
                slot_global=[first + s for s in range(local)],
                fast_map=maps[0],
                slow_map=maps[1],
                slow=dict(zip(("w", "s"), host)),
                card=card,
                fast_rows_tensors=lambda card=card: card,
                data=data,
                layer_name=f"layers.{layer}",
                on_rows_written=lambda slots: None,
            )
        )
    return out


class _Sim:
    """An `ExpertCache` over simulated layers, driven without its thread. Every
    queued step checks, when it runs, that each expert is mapped once and that
    the row its map names holds the expert's bytes."""

    def __init__(self, options=None, **kw):
        self.tiers = _tiers(options or xc.CacheOptions(), **kw)
        self.compute, self.copies, self.bad = _Queue(), _Copies(), 0
        self.cache = xc.ExpertCache(
            self.tiers, torch.device("cpu"), _Ops(self.compute), self.copies, _Event
        )

    def check(self) -> None:
        for t in self.tiers:
            for slot, g in enumerate(t.slot_global):
                f, s = int(t.fast_map[g]), int(t.slow_map[g])
                rows, at = (t.card, f) if f >= 0 else (list(t.slow.values()), s)
                ok = (f >= 0) != (s >= 0) and all(
                    torch.equal(r[at], d[slot]) for r, d in zip(rows, t.data)
                )
                self.bad += not ok

    def step(self, keep=3) -> None:
        self.compute.put(self.check, is_step=True)
        self.cache.flip()
        self.compute.run(keep)

    def spoil_free_rows(self) -> None:
        """What a later copy may do to every row the allocators give out."""
        for layer, t in enumerate(self.tiers):
            for alloc, rows in (
                (self.cache.rows.card[layer], t.card),
                (self.cache.rows.host[layer], list(t.slow.values())),
            ):
                for row in alloc.free_rows():
                    for r in rows:
                        r[row] = GARBAGE

    def swap(self, rng, layers=None) -> list:
        """One random swap in each of ``layers`` that has a spare row."""
        rows, swaps = self.cache.rows, []
        for layer in layers or range(len(self.tiers)):
            free = ~rows.busy[layer]
            hot = np.flatnonzero(~rows.fast[layer] & free)
            cold = np.flatnonzero(rows.fast[layer] & free)
            if len(hot) and len(cold):
                pick = int(rng.choice(hot)), int(rng.choice(cold))
                swaps.append(rows.begin(layer, *pick, self.cache.steps))
        swaps = [s for s in swaps if s is not None]
        self.cache.move(swaps)
        return swaps


def _churn(sim, steps=400) -> None:
    rng = np.random.default_rng(1)
    for _ in range(steps):
        sim.spoil_free_rows()
        sim.swap(rng)
        sim.step()
    sim.compute.run()


def test_every_queued_step_reads_whole_experts_while_rows_are_reused():
    sim = _Sim()
    _churn(sim)
    assert sim.cache.stats["swaps"] > 300 and sim.cache.stats["checksum_failures"] == 0
    assert sim.bad == 0


def test_control_without_the_quarantine_a_queued_step_reads_a_reused_row(monkeypatch):
    release = RowAllocator.release
    monkeypatch.setattr(
        RowAllocator, "release", lambda self, rows, event: release(self, rows, None)
    )
    sim = _Sim()
    _churn(sim)
    assert sim.bad > 0


@pytest.mark.parametrize("call", ["copy_async", "wait"])
def test_a_failed_copy_stops_the_cache_and_leaves_every_expert_mapped(call):
    sim, rng = _Sim(), np.random.default_rng(2)
    for _ in range(5):
        sim.swap(rng)
        sim.step()
    sim.compute.run()
    fast = sim.cache.rows.fast
    free = [a.free_count for a in sim.cache.rows.card]
    sim.copies.fail.add(call)
    # The planner thread's loop: one step's counts that ask for swaps.
    counts = torch.zeros(len(sim.tiers), 16, dtype=torch.int32)
    counts[:, 8:] = torch.from_numpy(np.where(fast, 0, 50).astype(np.int32))
    sim.cache.steps += 1
    sim.cache._post((sim.cache.steps, _Event(), counts, fast))
    sim.cache._post(None)
    sim.compute.run()
    sim.cache._run()
    assert sim.cache.failed and sim.cache.state()["failed"]
    # the rows a copy may still write to are never handed out again
    assert [a.free_count for a in sim.cache.rows.card] == [n - 1 for n in free]
    swaps = sim.cache.stats["swaps"]
    for _ in range(5):
        sim.cache.decode_tokens = 1
        sim.cache.step(counts)  # serving goes on, without the cache
        sim.spoil_free_rows()
        sim.step()
    sim.compute.run()
    assert sim.cache._thread is None and sim.cache.stats["swaps"] == swaps
    assert np.array_equal(sim.cache.rows.fast, fast) and sim.bad == 0


def test_a_corrupt_only_copy_stays_where_it_is_and_is_reported():
    sim = _Sim()
    sim.tiers[1].slow["w"][2, 100] ^= 4  # slot 6: one flipped bit in host memory
    swap = sim.cache.rows.begin(1, 6, 0, 0)
    sim.cache.move([swap])
    assert sim.cache.stats["checksum_failures"] == 1 and not sim.cache._ready
    # never moved, so the damage stays in one place; the other slot is free
    assert sim.cache.rows.busy[1].nonzero()[0].tolist() == [6]
    assert sim.cache.rows.card[1].free_count == 2


def test_a_corrupt_new_host_row_is_not_used():
    sim = _Sim()
    swap = sim.cache.rows.begin(1, 6, 0, 0)

    def flip_a_bit():
        sim.tiers[1].slow["s"][swap.host_row, 7] ^= 1

    sim.copies.after = flip_a_bit
    sim.cache.move([swap])
    assert sim.cache.stats["checksum_failures"] == 1 and not sim.cache._ready
    assert not sim.cache.rows.busy.any()
    sim.copies.after = lambda: None
    swap = sim.cache.rows.begin(1, 6, 0, 0)
    sim.cache.move([swap])
    sim.step()
    sim.compute.run()
    assert sim.cache.stats["swaps"] == 1
    sim.step()
    sim.compute.run()
    assert sim.bad == 0


def test_without_checksums_nothing_is_summed(monkeypatch):
    monkeypatch.setattr(xc, "row_checksums", None)
    sim = _Sim(xc.CacheOptions(checksum=False))
    _churn(sim, 20)
    assert sim.cache.stats["swaps"] > 0 and sim.bad == 0


def _wait_for(cond, seconds=20.0) -> None:
    end = time.monotonic() + seconds
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.001)


def test_the_thread_brings_the_called_experts_onto_the_card():
    sim = _Sim(xc.CacheOptions(swaps=2))
    calls = torch.zeros(3, 16, dtype=torch.int32)
    calls[:, 12:16] = 5  # the four experts that start in host memory
    try:
        warm_up = torch.zeros_like(calls)
        warm_up[:, 8:12] = 10**6  # left there by dummy tokens
        sim.cache.decode_tokens = 1
        sim.cache.step(warm_up)
        for _ in range(199):
            sim.cache.decode_tokens = 1
            sim.cache.step(calls)
            sim.step()
            _wait_for(lambda: sim.cache._free.qsize() == sim.cache._buffers)
        assert sim.cache.rows.fast[:, 4:].all() and not sim.cache.rows.fast[:, :4].any()
        state = sim.cache.state()
        assert state["swaps"] == 12 and state["bytes"] == 24 * sum(BYTES)
        assert state["calls"] == 199 * 3 * 4 * 5
        assert state["hits"] > 0.85 * state["calls"] and state["lag_max"] >= 1
        # prefill steps carry no decode token: nothing is read or planned
        sim.cache.step(calls)
        _wait_for(lambda: not sim.cache._counts)
        assert sim.cache.state()["calls"] == state["calls"]
    finally:
        sim.cache.close()
    sim.compute.run()
    assert sim.bad == 0 and sim.cache._thread is None


def test_the_planner_acts_while_later_steps_are_queued():
    """The counts of steps that have not run yet wait behind the ones it reads:
    that is not being behind."""

    class Pending(_Event):
        def __init__(self):
            self.done = threading.Event()

        def synchronize(self):
            assert self.done.wait(20)

        def query(self):
            return self.done.is_set()

    sim = _Sim()
    events: deque = deque()
    sim.cache._event = lambda: events.append(Pending()) or events[-1]
    calls = torch.zeros(3, 16, dtype=torch.int32)
    calls[:, 12:16] = 5
    sim.cache.steps = 1  # past the warm-up's counts
    try:
        for step in range(40):
            sim.cache.decode_tokens = 1
            sim.cache.step(calls)
            sim.step()
            if len(events) > 3:  # three steps stay queued behind the one read
                events.popleft().done.set()
                _wait_for(lambda n=step - 2: sim.cache.stats["calls"] >= n * 60)
                time.sleep(0.002)
        assert sim.cache.rows.fast[:, 4:].all()
    finally:
        for event in events:
            event.done.set()
        sim.cache.close()
    sim.compute.run()
    assert sim.bad == 0


def test_a_slow_planner_drops_counts_and_never_blocks_the_step():
    sim = _Sim()
    gate = threading.Event()
    sim.copies.after = lambda: gate.wait(20)
    calls = torch.zeros(3, 16, dtype=torch.int32)
    calls[:, 12:16] = 5
    try:
        start = time.monotonic()
        for _ in range(xc._READBACKS + 20):
            sim.cache.decode_tokens = 1
            sim.cache.step(calls)
        assert time.monotonic() - start < 5
        assert sim.cache.stats["dropped_steps"] >= 10
        assert sim.cache._buffers == xc._READBACKS
    finally:
        gate.set()
        sim.cache.close()


def test_two_ranks_move_their_own_experts_only():
    """Expert parallel: no message between the ranks, and each physical expert
    stays with its rank and is served once whatever each rank decides."""
    ranks = [_Sim(first=0, seed=0), _Sim(first=8, seed=1)]
    rngs = [np.random.default_rng(3), np.random.default_rng(4)]
    for step in range(60):
        for sim, rng in zip(ranks, rngs):
            if rng.random() < 0.7:
                sim.swap(rng)
            sim.step()
        if step % 10 == 0:
            for sim in ranks:
                sim.compute.run()
            for a, b in zip(ranks[0].tiers, ranks[1].tiers):
                maps = torch.stack([a.fast_map, a.slow_map, b.fast_map, b.slow_map])
                assert ((maps >= 0).sum(0) == 1).all()
    for sim in ranks:
        sim.compute.run()
        assert sim.bad == 0
    assert not np.array_equal(ranks[0].cache.rows.fast, ranks[1].cache.rows.fast)


# -- the real tiers, config, EPLB ----------------------------------------------


def _cpu_layer(monkeypatch, cache):
    monkeypatch.setattr(xt, "_xpu_fused_moe", lambda: tt._BindOnlyFusedMoe)
    monkeypatch.setattr(xt, "_ARENA", tt._PageableArena())
    monkeypatch.setattr(
        "vllm.utils.torch_utils.get_accelerator_view_from_cpu_tensor", lambda t: t
    )
    data = tt._mxfp4_bytes(6, 64, 32)
    return data, tt._mxfp4_layer(monkeypatch, data, 2, 2, 8.0, cache=cache)


def test_the_tiers_carry_spare_rows_and_refuse_access_by_slot(monkeypatch):
    options = xc.CacheOptions(spare_rows=3)
    data, (layer, experts, tiers) = _cpu_layer(monkeypatch, options)
    assert (tiers.card_rows, tiers.num_pool_rows) == (5, 7)
    assert layer.w2_weight.shape[0] == 5
    assert all(len(t) == 7 for t in tiers.slow.values())
    cache = xc.ExpertCache(
        [None, tiers], torch.device("cpu"), _Ops(_Queue()), _Copies(), _Event
    )
    names = {"w13": "w13_weight", "w2": "w2_weight"}
    names |= {f"{k}_scales": f"{v}_scale" for k, v in names.items()}
    by_slot = xc.row_checksums([data[names[k]].view(6, -1) for k in tiers.slow])
    assert cache.checksums.tolist() == [by_slot.tolist()]
    assert cache.expert_bytes == tiers.slot_bytes()
    # counts of row 1 of the model's loads belong to this layer
    assert cache._pick[0].tolist() == [[1]]

    weights = experts.eplb_expert_weights(layer)
    assert all(w.view(torch.uint8).tiers is tiers for w in weights)
    for access in (
        lambda w: w[0],
        lambda w: w.view(torch.uint8)[0],  # how the model registers them
        lambda w: w.rows_written([0]),
        lambda w: w.tier_of(0),
    ):
        with pytest.raises(RuntimeError, match="expert cache"):
            access(weights[0])


def test_the_combine_does_not_depend_on_the_tier_by_default(monkeypatch):
    _, (_, experts, _) = _cpu_layer(monkeypatch, xc.CacheOptions())
    experts.combine_mode, experts.combine_explicit = "split", False
    experts.impl_apply_kwargs = {}
    monkeypatch.setattr(xpu_moe, "fused_moe_has_output_hook", lambda: True)
    assert experts._tiered_combine_mode(None) == "rank"
    monkeypatch.setattr(xpu_moe, "fused_moe_has_output_hook", lambda: False)
    with pytest.raises(ValueError, match="depends on timing"):
        experts._tiered_combine_mode(None)
    experts.combine_explicit = True  # the user accepts it
    assert experts._tiered_combine_mode(None) == "split"
    _, (_, plain, _) = _cpu_layer(monkeypatch, None)
    plain.combine_mode, plain.combine_explicit = "split", False
    assert plain._tiered_combine_mode(None) == "split"


def _config(
    eplb=None, uva=None, enable_eplb=True, store=None, elastic=False, sleep=False
):
    from vllm.config.offload import OffloadConfig, UVAOffloadConfig
    from vllm.config.parallel import EPLBConfig

    base = {
        "cpu_offload_gb": 8,
        "cpu_offload_per_expert": True,
        "cpu_offload_expert_cache": True,
    }
    return SimpleNamespace(
        offload_config=OffloadConfig(uva=UVAOffloadConfig(**base | (uva or {}))),
        parallel_config=SimpleNamespace(
            enable_eplb=enable_eplb,
            enable_elastic_ep=elastic,
            eplb_config=EPLBConfig(**{"rebalance": False} | (eplb or {})),
        ),
        expert_store_config=store,
        model_config=SimpleNamespace(enable_sleep_mode=sleep),
    )


@pytest.mark.parametrize(
    "kw, why",
    [
        ({"uva": {"cpu_offload_per_expert": False}}, "--cpu-offload-per-expert"),
        ({"uva": {"cpu_offload_gb": 0}}, "--cpu-offload-gb"),
        ({"enable_eplb": False}, "--enable-eplb"),
        ({"eplb": {"rebalance": True}}, "rebalance to false"),
        ({"eplb": {"state_path": "/x"}}, "state_path"),
        ({"eplb": {"trace_path": "/x", "trace_sample": 4}}, "trace_sample"),
        ({"store": SimpleNamespace(enabled=True)}, "--expert-store-config"),
        ({"elastic": True}, "elastic"),
        ({"sleep": True}, "sleep"),
    ],
)
def test_unsupported_combinations_are_refused(kw, why):
    from vllm.config import VllmConfig

    VllmConfig._verify_expert_cache(_config())
    with pytest.raises(ValueError, match=why):
        VllmConfig._verify_expert_cache(_config(**kw))
    if "uva" not in kw:  # and allowed without the cache
        VllmConfig._verify_expert_cache(
            _config(**kw, uva={"cpu_offload_expert_cache": False})
        )


def test_the_flags_reach_the_options(monkeypatch):
    import argparse

    monkeypatch.setattr("vllm.platforms.current_platform.device_type", "cpu")

    from vllm.engine.arg_utils import EngineArgs

    parser = EngineArgs.add_cli_args(argparse.ArgumentParser())
    args = parser.parse_args([])
    assert args.cpu_offload_expert_cache is False
    off = _config(uva={"cpu_offload_expert_cache": False})
    assert off.offload_config.uva.expert_cache_options() is None
    assert _config().offload_config.uva.expert_cache_options() == xc.CacheOptions()
    given = {"swaps": "4", "half-life": "32", "spare-rows": "3", "swaps-per-layer": "2", "min-gain": "4"}
    flags = [x for k, v in given.items() for x in (f"--cpu-offload-cache-{k}", v)]
    flags += ["--cpu-offload-expert-cache", "--no-cpu-offload-cache-checksum"]
    args = parser.parse_args(flags)
    names = ("swaps", "half_life", "spare_rows", "checksum", "swaps_per_layer", "min_gain")
    uva = {
        f"cpu_offload_cache_{n}": getattr(args, f"cpu_offload_cache_{n}") for n in names
    }
    assert args.cpu_offload_expert_cache
    options = _config(uva=uva).offload_config.uva.expert_cache_options()
    assert options == xc.CacheOptions(4, 32.0, 3, False, 2, 4.0)


def _eplb_with_cache(monkeypatch, **eplb):
    """A one-rank `EplbState` whose model has a dense, then two cached layers."""
    from tests.distributed.eplb_single_rank import (
        FakeMoEModel,
        add_model,
        single_rank_eplb,
    )
    from vllm.distributed.eplb.expert_weights import CachedExpertWeight

    compute, real = _Queue(), xc.ExpertCache
    monkeypatch.setattr(
        xc,
        "ExpertCache",
        lambda tiers, device: real(tiers, device, _Ops(compute), _Copies(), _Event),
    )
    state = single_rank_eplb(monkeypatch, rebalance=False, **eplb)
    tiers = _tiers(xc.CacheOptions(), layers=2, first=0, num_global=8)
    weights = [[torch.zeros(8, 16)]] + [
        [CachedExpertWeight((c[:4], h[:4]), t) for c, h in zip(t.card, t.slow.values())]
        for t in tiers
    ]
    model = FakeMoEModel(num_layers=3, num_logical=8, weights=weights)
    add_model(state, model)
    return state, next(iter(state.model_states.values())), compute


def test_the_trace_names_logical_experts_while_the_cache_moves_them(
    monkeypatch, tmp_path
):
    from tests.distributed.test_eplb_trace import analyze

    path = str(tmp_path / "trace")
    state, model_state, compute = _eplb_with_cache(
        monkeypatch, trace_path=path, trace_interval=5
    )
    # another placement than the identity, as a warm start leaves it
    p2l = torch.tensor([3, 1, 7, 0, 2, 6, 5, 4]).repeat(3, 1)
    model_state.physical_to_logical_map.copy_(p2l)
    rng, cache, expected = np.random.default_rng(5), state._expert_cache, []
    assert state._should_record_current_step() and state.counts_decode_only
    try:
        for _ in range(8):
            total = np.zeros((3, 8), dtype=np.int64)
            for _ in range(5):
                load = rng.integers(0, 9, size=(3, 8)) * np.arange(8)  # by logical id
                model_state.expert_load_pass += torch.from_numpy(
                    load[:, p2l[0]].astype(np.int32)
                )
                cache.decode_tokens = 1
                cache.steps += cache.steps == 0
                state.step()
                assert not model_state.expert_load_pass.any()
                compute.run()
                _wait_for(lambda: cache._free.qsize() == cache._buffers)
                total += load
            expected.append(total)
        assert cache.stats["swaps"] >= 6
        # the most called logical experts, wherever their physical slots are
        assert set(p2l[0][torch.from_numpy(cache.rows.fast[0])].tolist()) >= {5, 6, 7}
        assert torch.equal(model_state.physical_to_logical_map, p2l)
        state._trace.drain()
        trace = analyze.read_trace([path])
        assert np.array_equal(trace.counts, np.stack(expected))
    finally:
        state.stop_async_loop()
    assert cache._thread is None


def test_only_decode_tokens_are_counted(monkeypatch):
    from vllm.v1.worker.gpu.eplb_utils import EPLBController

    state, model_state, _ = _eplb_with_cache(monkeypatch)
    model_state.num_unpadded_tokens_tensors = [torch.zeros(1, dtype=torch.int32)]
    controller = object.__new__(EPLBController)
    controller.state = state
    controller.parallel_config = SimpleNamespace(
        enable_eplb=True, eplb_config=state.parallel_config.eplb_config
    )

    def counted(prefilling, scheduled):
        batch = SimpleNamespace(
            num_reqs=len(prefilling),
            is_prefilling_np=np.array(prefilling + [False]),  # a stale entry
            num_scheduled_tokens=np.array(scheduled + [99]),
        )
        state._expert_cache.decode_tokens = 0
        controller.prepare_forward(
            SimpleNamespace(), sum(scheduled), None, any(prefilling), batch
        )
        n = int(model_state.num_unpadded_tokens_tensors[0])
        assert n == state._expert_cache.decode_tokens
        return n

    assert counted([False, False], [1, 4]) == 5
    assert counted([False, False, True, False], [1, 4, 2048, 1]) == 5
    assert counted([True], [4096]) == 0


def test_without_the_cache_the_window_and_the_counts_are_unchanged(monkeypatch):
    from tests.distributed.eplb_single_rank import (
        FakeMoEModel,
        add_model,
        single_rank_eplb,
    )

    state = single_rank_eplb(monkeypatch, step_interval=100, window_size=5)
    add_model(state, FakeMoEModel(num_layers=1, num_logical=4))
    assert state._expert_cache is None and not state.counts_decode_only
    assert not state._should_record_current_step()
    model_state = next(iter(state.model_states.values()))
    model_state.num_unpadded_tokens_tensors = [torch.zeros(1, dtype=torch.int32)]
    state.prepare_forward(SimpleNamespace(), 7, None, None, 3)
    assert int(model_state.num_unpadded_tokens_tensors[0]) == 7


# -- one card: captured graphs, the real copy list and the real kernels ---------

TOPK, LIMIT, DEV = 10, 2.0, "xpu:0"
FLIPS = int(os.environ.get("VLLM_TEST_CACHE_FLIPS", 500))
_on_card = pytest.mark.skipif(
    not tt._xpu_ready() or "l0copy" not in os.environ.get("LD_PRELOAD", ""),
    reason="needs an XPU, its MoE kernels and libl0copy.so preloaded",
)


class _Card:
    """Clamped MXFP4 layers with experts of Mistral 5 Nano's size behind one
    captured graph, and each input's output with every expert in VRAM."""

    def __init__(self, mp, layers=4, e=64, fast=40, tokens=1, inputs=8, options=None):
        self.e, self.tokens = e, tokens
        gen = torch.Generator().manual_seed(11)
        self.x = (torch.randn(inputs, tokens, 1536, generator=gen) * 0.5).bfloat16()
        self.w = torch.softmax(torch.randn(inputs, tokens, TOPK, generator=gen), -1)
        ids = torch.rand(inputs, layers, tokens, e, generator=gen).topk(TOPK).indices
        self.x, self.w = self.x.to(DEV), self.w.to(DEV)
        self.ids = ids.to(DEV, torch.int32)
        mp.setattr(xt, "_ARENA", xt._PinnedArena())
        self.built, ref = [], []
        for layer in range(layers):
            # one more expert than is routed: the reference's one host row
            data = tt._mxfp4_bytes(e + 1, 1536, 7168, seed=layer)
            whole = tt._mxfp4_layer(mp, data, e, TOPK, LIMIT, DEV)
            ref.append(whole)
            self.built.append(
                tt._mxfp4_layer(
                    mp, data, fast, TOPK, LIMIT, DEV, cache=options or xc.CacheOptions()
                )
            )
        self.tiers = [b[2] for b in self.built]
        self.reference = ref
        self.now = [self.x[0].clone(), self.w[0].clone(), self.ids[0].clone()]
        self.graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(self.graph):
            self.out = self.layers(self.built, *self.now)
        self.bad = torch.zeros((), dtype=torch.int64, device=DEV)
        self.set_reference()
        self.cache = xc.ExpertCache(self.tiers, torch.device(DEV))

    def layers(self, built, x, w, ids):
        out = []
        for i, (layer, experts, _) in enumerate(built):
            out.append(torch.empty_like(x))
            experts.apply(
                out[-1], x, layer.w13_weight, layer.w2_weight, w, ids[i],
                MoEActivation.CLAMPED_RELU2_NO_MUL, self.e + 1,
                None, None, None, torch.empty(0), torch.empty(0), None, False,
            )  # fmt: skip
        return torch.stack(out)

    def set_reference(self) -> None:
        self.want = torch.stack(
            [
                self.layers(self.reference, *bank)
                for bank in zip(self.x, self.w, self.ids)
            ]
        )
        assert self.want.isfinite().all() and self.want.any(-1).all()

    def step(self, k: int):
        """Enqueue one replay on input ``k`` and its comparison."""
        for now, bank in zip(self.now, (self.x, self.w, self.ids)):
            now.copy_(bank[k])
        self.graph.replay()
        self.bad += (self.out != self.want[k]).any()
        event = torch.xpu.Event()
        event.record()
        return event


class _Mover(threading.Thread):
    """Swaps random experts through ``ExpertCache.move`` while the main thread
    replays, and overwrites every row the allocators give out."""

    def __init__(self, cache):
        super().__init__(daemon=True)
        from vllm.v1.kv_offload.cpu.l0copy import List

        self.cache, self.stopped, self.error = cache, False, None
        self.list = List(cache.card[0][0].data_ptr(), 1)
        size = max(w.shape[1] for w in cache.card[0])
        self.garbage = torch.full((size,), GARBAGE, dtype=torch.uint8).pin_memory()
        self.spoilt: set = set()
        self.rng = np.random.default_rng(6)
        self.overwritten = 0

    def spoil(self) -> None:
        dst, sizes = [], []
        for layer, (card, host) in enumerate(zip(self.cache.card, self.cache.host)):
            for row in self.cache.rows.card[layer].free_rows():
                if ("card", layer, row) not in self.spoilt:
                    self.spoilt.add(("card", layer, row))
                    dst += [w.data_ptr() + row * w.shape[1] for w in card]
                    sizes += [w.shape[1] for w in card]
                    self.overwritten += 1
            for row in self.cache.rows.host[layer].free_rows():
                if ("host", layer, row) not in self.spoilt:
                    self.spoilt.add(("host", layer, row))
                    for w in host:
                        ctypes.memset(
                            w.data_ptr() + row * w.shape[1], GARBAGE, w.shape[1]
                        )
                    self.overwritten += 1
        if dst:
            self.list.copy_async(dst, [self.garbage.data_ptr()] * len(dst), sizes, 0)
            self.list.wait(0)

    def swap(self) -> int:
        """Overwrite the free rows, then move a random pair in every layer
        that has spare rows."""
        self.spoil()
        rows, swaps = self.cache.rows, []
        for layer in range(len(self.cache.tiers)):
            fast, free = rows.fast[layer], ~rows.busy[layer]
            hot = self.rng.choice(np.flatnonzero(~fast & free))
            cold = self.rng.choice(np.flatnonzero(fast & free))
            with self.cache._lock:
                swap = rows.begin(layer, int(hot), int(cold), self.cache.steps)
            if swap is not None:
                self.spoilt -= {
                    ("card", layer, swap.card_row),
                    ("host", layer, swap.host_row),
                }
                swaps.append(swap)
        self.cache.move(swaps)
        return len(swaps)

    def run(self) -> None:
        try:
            while not self.stopped:
                if not self.swap():
                    time.sleep(0.0005)
        except Exception as e:
            self.error = e


def _replay_while_moving(card, flips, seconds=400.0) -> dict:
    """Replays with three steps queued behind the running one until ``flips``
    swaps have been flipped."""
    cache, mover, events = card.cache, _Mover(card.cache), deque()
    depth, steps, start = [], 0, time.monotonic()
    mover.start()
    try:
        while cache.stats["swaps"] < flips and mover.error is None:
            assert time.monotonic() - start < seconds, cache.stats
            events.append(card.step(steps % len(card.x)))
            steps += 1
            cache.steps += 1
            ready, before = bool(cache._ready), cache.stats["swaps"]
            if ready:
                depth.append(sum(not e.query() for e in events))
            cache.flip()
            assert not ready or cache.stats["swaps"] > before
            while len(events) > 3:
                events.popleft().synchronize()
    finally:
        mover.stopped = True
        mover.join()
        torch.xpu.synchronize()
    assert mover.error is None, mover.error
    cache.flip()
    took = time.monotonic() - start
    return {
        "steps": steps,
        "wrong_steps": int(card.bad),
        "queued_at_flip": np.bincount(depth, minlength=5).tolist(),
        "rows_overwritten": mover.overwritten,
        "seconds": round(took, 1),
        **cache.state(),
    }


@pytest.fixture
def staging():
    """An offloader that stages steps of 64 tokens and more."""
    from vllm.model_executor.offloader import get_offloader, set_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    previous, offloader = get_offloader(), UVAOffloader(0, stage_min_tokens=64)
    set_offloader(offloader)
    yield offloader
    torch.xpu.synchronize()
    set_offloader(previous)


@_on_card
@pytest.mark.parametrize("copy_in, tokens", [(False, 1), (True, 1), (True, 3)])
@torch.inference_mode()
def test_replayed_graphs_stay_bit_equal_while_experts_change_places(
    monkeypatch, staging, copy_in, tokens
):
    """In place, and with the host rows copied in (VLLM_XPU_EXPERT_COPY_IN)."""
    monkeypatch.setenv("VLLM_XPU_EXPERT_COPY_IN", str(int(copy_in)))
    card = _Card(monkeypatch, tokens=tokens)
    assert bool(staging.expert_stager._buffers) == copy_in
    for k in range(len(card.x)):
        card.step(k)
    assert int(card.bad) == 0
    got = _replay_while_moving(card, FLIPS)
    print("\nflips:", got)
    assert got["wrong_steps"] == 0 and got["checksum_failures"] == 0
    assert got["swaps"] >= FLIPS and got["rows_overwritten"] >= FLIPS
    assert np.median(np.repeat(range(5), got["queued_at_flip"])) >= 3
    # every expert's bytes are where the maps say, and nothing was lost
    rows = card.cache.rows
    for layer, tiers in enumerate(card.tiers):
        maps = rows.maps(layer, card.cache.slot_global[layer], tiers.num_global)
        assert np.array_equal(maps[0], tiers.fast_map.cpu().numpy())
        assert np.array_equal(maps[1], tiers.slow_map.cpu().numpy())
        for slot in range(tiers.num_local):
            side = card.cache.card if rows.fast[layer, slot] else card.cache.host
            row = int(rows.row[layer, slot])
            got = xc.row_checksums([w[row : row + 1] for w in side[layer]])
            assert int(got) == card.cache.checksums[layer, slot]


@_on_card
@torch.inference_mode()
def test_control_without_the_quarantine_replayed_graphs_go_wrong(monkeypatch):
    release = RowAllocator.release
    monkeypatch.setattr(
        RowAllocator, "release", lambda self, rows, event: release(self, rows, None)
    )
    got = _replay_while_moving(_Card(monkeypatch), min(FLIPS, 500))
    print("\ncontrol:", got)
    assert got["wrong_steps"] > 0


@_on_card
@pytest.mark.parametrize("prefetch", [False, True])
@torch.inference_mode()
def test_steps_that_stage_the_host_rows_see_every_flip(monkeypatch, prefetch):
    """Large steps read device copies of the host rows (the next layer's made
    ahead of time with ``prefetch``): none of them may outlive a flip."""
    from vllm.model_executor.offloader import get_offloader, set_offloader
    from vllm.model_executor.offloader.uva import UVAOffloader

    card = _Card(monkeypatch, layers=3, tokens=8, inputs=4)
    mover, previous = _Mover(card.cache), get_offloader()
    offloader = UVAOffloader(0, stage_min_tokens=1, stage_prefetch=prefetch)
    set_offloader(offloader)
    events: deque = deque()

    def steps(depth):
        for step in range(60):
            k = step % 4
            out = card.layers(card.built, card.x[k], card.w[k], card.ids[k])
            card.bad += (out != card.want[k]).any()
            events.append(torch.xpu.Event())
            events[-1].record()
            while len(events) > depth:
                events.popleft().synchronize()
            if not depth:  # a copy made ahead has read the rows as they were
                torch.xpu.synchronize()
            mover.swap()
            card.cache.flip()

    try:
        steps(3)
        steps(0)
        assert int(card.bad) == 0 and card.cache.stats["swaps"] >= 120
        assert offloader.expert_stager._rings or not prefetch
        if prefetch:  # the control: copies made before a flip are kept
            offloader.expert_stager.invalidate = lambda: None
            steps(0)
            assert int(card.bad) > 0
    finally:
        torch.xpu.synchronize()
        set_offloader(previous)


@_on_card
@torch.inference_mode()
def test_the_cache_follows_sessions_on_the_card(monkeypatch):
    """The whole path: counts on the device, the planner thread, swaps and
    flips between replays, for sessions that call different experts."""
    card = _Card(monkeypatch, inputs=16)
    e, layers, rng = card.e, len(card.tiers), random.Random(3)
    sessions = 2
    for s in range(sessions):  # inputs 0-7 and 8-15; the second likes host slots
        for k in range(8 * s, 8 * s + 8):
            for layer in range(layers):
                pool = range(e - 24, e) if s else range(8, 32)
                picked = rng.sample(pool, TOPK)
                card.ids[k, layer, 0] = torch.tensor(picked, dtype=torch.int32)
    card.set_reference()
    load = torch.zeros(layers, e + 1, dtype=torch.int32, device=DEV)
    ones = torch.ones((layers, TOPK), dtype=torch.int32, device=DEV)
    cache, events, hits, counted = card.cache, deque(), [], []
    try:
        for s in (0, 1, 0):
            for step in range(250):
                if step % 50 == 0:
                    _wait_for(lambda: cache._free.qsize() == cache._buffers)
                    counted.append((cache.stats["calls"], cache.stats["hits"]))
                k = 8 * s + step % 8
                events.append(card.step(k))
                load.scatter_add_(1, card.ids[k].view(layers, TOPK).long(), ones)
                cache.decode_tokens = 1
                cache.step(load)
                load.zero_()
                while len(events) > 3:
                    events.popleft().synchronize()
            _wait_for(lambda: cache._free.qsize() == cache._buffers)
            counted.append((cache.stats["calls"], cache.stats["hits"]))
            grown = np.diff(np.array(counted[-6:]), axis=0)
            hits.append((grown[:, 1] / grown[:, 0]).round(3).tolist())
    finally:
        cache.close()
        torch.xpu.synchronize()
    print("\nsessions, hit share per 50 steps:", hits, cache.state())
    assert int(card.bad) == 0 and cache.stats["checksum_failures"] == 0
    # 24 experts called, 40 on the card: all of them after each change
    assert min(h[-1] for h in hits) > 0.99


def test_budget_per_stage():
    from vllm.config import VllmConfig
    from vllm.config.offload import UVAOffloadConfig

    def check(stages, **kw):
        uva = UVAOffloadConfig(cpu_offload_gb=19, cpu_offload_per_expert=True)
        for k, v in kw.items():
            setattr(uva, k, v)
        config = SimpleNamespace(
            offload_config=SimpleNamespace(uva=uva),
            parallel_config=SimpleNamespace(pipeline_parallel_size=stages),
        )
        VllmConfig._verify_offload_per_stage(config)
        return [uva.expert_budget_gb(i) for i in range(stages)]

    assert check(3) == [19, 19, 19]
    assert check(3, cpu_offload_gb_per_stage=[17.5, 20, 19]) == [17.5, 20, 19]
    for bad in (
        dict(cpu_offload_gb_per_stage=[20, 20]),
        dict(cpu_offload_gb_per_stage=[20, 0, 20]),
        dict(cpu_offload_gb_per_stage=[20, 20, 20], cpu_offload_per_expert=False),
        dict(cpu_offload_gb_per_stage=[20, 20, 20], cpu_offload_pinned_gb=5),
    ):
        with pytest.raises(ValueError, match="per-stage"):
            check(3, **bad)
