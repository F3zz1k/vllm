# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Expert tiers that follow the session (``--cpu-offload-expert-cache``).

The expert tiers (``xpu_expert_tiers``) keep some of a rank's expert slots in
card rows and the others in pinned host rows, each expert in one of the two.
Here a host thread moves the experts that decode steps use onto the card, and
the least used ones off it, while the model serves. A step that needs an expert
still in host memory reads it in place, as without the cache.

One swap exchanges a pinned slot (``hot``) and a card slot (``cold``):

1. Both experts are copied into spare rows, ``hot`` to the card and ``cold`` to
   host memory, on a copy list of our own beside compute. No map entry points
   at a spare row, and the source rows stay mapped and unchanged.
2. When the host has seen the copies end (and the checksums agree), the step
   thread rewrites the layer's two maps between two steps. The maps and rows
   are the tensors the graphs were captured with; only their contents change.
3. The two source rows are spare rows again once an event recorded behind the
   map writes has completed: every step queued before the flip is done then.

So at each moment every expert has a complete row that its map entry points at,
and a copy that fails changes nothing the kernels read.

The counts are the router's ``expert_load_pass``, of decode tokens only
(``EplbState.prepare_forward``), copied to the host behind each step without
waiting for it. A decision is therefore a few steps old when it takes effect.
Each rank plans for the slots it owns: a swap changes which row serves a
physical expert on its own rank, not which rank or physical id serves it, so
EPLB's maps, the load trace and the other ranks do not see it.
"""

import atexit
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.model_executor.offloader.expert_tier_map import (
    RowAllocator,
    RowsUnavailable,
    TorchStreamOps,
)
from vllm.utils.torch_utils import PIN_MEMORY

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.xpu_expert_tiers import ExpertTiers

logger = init_logger(__name__)

# An expert enters the card when its decayed count exceeds the leaving one's by
# this factor and ``min_gain`` calls, so near-equal experts do not trade places.
_HYSTERESIS = 1.25
_READBACKS = 8  # steps whose counts may wait for the planner; more are dropped
_LOG_EVERY_S = 60.0
_SUM_WORDS = 512  # 8-byte words per block sum of the row checksum


@dataclass(frozen=True)
class CacheOptions:
    """The cache's settings (``UVAOffloadConfig.cpu_offload_cache_*``)."""

    swaps: int = 8
    half_life: float = 64.0
    spare_rows: int = 2
    checksum: bool = True
    swaps_per_layer: int = 1
    min_gain: float = 0.5


@dataclass
class Swap:
    layer: int
    hot: int  # slot entering the card
    cold: int  # slot leaving it
    card_row: int  # spare rows the copies go to
    host_row: int
    step: int  # the step whose counts decided it


class CacheRows:
    """Which row serves each slot of a rank, ``[layers, slots]``, and the spare
    rows. At load slot ``s`` is card row ``s`` below ``num_fast`` and host row
    ``s - num_fast`` from there on. ``begin`` and ``abandon`` run on the
    planner's thread, ``finish`` and ``release`` on the step thread."""

    def __init__(
        self,
        layers: int,
        slots: int,
        num_fast: int,
        spare: int,
        done: Callable[[Any], bool],
    ):
        num_slow = slots - num_fast
        self.fast = np.zeros((layers, slots), dtype=bool)
        self.fast[:, :num_fast] = True
        self.row = np.arange(slots, dtype=np.int32)[None].repeat(layers, 0)
        self.row[:, num_fast:] -= num_fast
        # Slots of a swap that has not been flipped, and slots not to be moved.
        self.busy = np.zeros_like(self.fast)

        def allocators(n: int) -> list[RowAllocator]:
            return [
                RowAllocator(n + spare, range(n, n + spare), done)
                for _ in range(layers)
            ]

        self.card, self.host = allocators(num_fast), allocators(num_slow)

    def begin(self, layer: int, hot: int, cold: int, step: int) -> Swap | None:
        """Take a spare row on each side; None when one side has none free."""
        assert self.fast[layer, cold] and not self.fast[layer, hot]
        assert not self.busy[layer, [hot, cold]].any()
        try:
            (card_row,) = self.card[layer].acquire(1)
        except RowsUnavailable:
            return None
        try:
            (host_row,) = self.host[layer].acquire(1)
        except RowsUnavailable:
            self.card[layer].give_back_unused([card_row])
            return None
        self.busy[layer, [hot, cold]] = True
        return Swap(layer, hot, cold, card_row, host_row, step)

    def abandon(self, swap: Swap, movable: Sequence[int]) -> None:
        """Give up a swap whose copies have ended: its rows were never mapped.
        Of its slots only ``movable`` may be moved again. (A swap whose copies
        may still run keeps its rows and slots for good.)"""
        self.card[swap.layer].release([swap.card_row], None)
        self.host[swap.layer].release([swap.host_row], None)
        self.busy[swap.layer, list(movable)] = False

    def finish(self, swaps: Sequence[Swap]) -> list[tuple[int, int, int]]:
        """The swaps' copies serve their slots from now on. Returns (layer,
        card row, host row) of the rows they leave, for :meth:`release`."""
        fast = self.fast.copy()  # replaced, not changed: a reader keeps its own
        left = []
        for s in swaps:
            rows = self.row[s.layer]
            left.append((s.layer, int(rows[s.cold]), int(rows[s.hot])))
            rows[s.hot], rows[s.cold] = s.card_row, s.host_row
            fast[s.layer, s.hot], fast[s.layer, s.cold] = True, False
        self.fast = fast
        for s in swaps:
            self.busy[s.layer, [s.hot, s.cold]] = False
        return left

    def release(self, left: Sequence[tuple[int, int, int]], event: Any) -> None:
        """The rows are spare once ``event``, recorded after the map writes
        that unmapped them, has completed."""
        for layer, card_row, host_row in left:
            self.card[layer].release([card_row], event)
            self.host[layer].release([host_row], event)

    def maps(
        self, layer: int, slot_global: np.ndarray, num_global: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """(fast_map, slow_map): physical expert id -> row, -1 elsewhere."""
        fast, row = self.fast[layer], self.row[layer]
        out = np.full((2, num_global), -1, dtype=np.int32)
        out[0, slot_global[fast]] = row[fast]
        out[1, slot_global[~fast]] = row[~fast]
        return out[0], out[1]


class SwapPlanner:
    """Decayed calls per slot, and the swaps they ask for."""

    def __init__(
        self,
        layers: int,
        slots: int,
        half_life: float,
        per_layer: int = 1,
        min_gain: float = 0.5,
    ):
        self.per_layer = min(per_layer, slots)
        self.min_gain = min_gain
        self.decay = 0.5 ** (1.0 / half_life)
        self.score = np.zeros((layers, slots), dtype=np.float32)

    def add(self, counts: np.ndarray) -> None:
        """One decode step's calls per slot."""
        self.score *= self.decay
        self.score += counts

    def choose(self, fast: np.ndarray, busy: np.ndarray) -> list[tuple[int, int, int]]:
        """(layer, hot, cold), at most ``per_layer`` per layer: the most called
        slots off the card against the least called ones on it, largest gain
        first."""
        off = np.where(fast | busy, -np.inf, self.score)
        on = np.where(fast & ~busy, self.score, np.inf)
        n = self.per_layer
        hot = np.argsort(-off, 1, kind="stable")[:, :n]
        cold = np.argsort(on, 1, kind="stable")[:, :n]
        # The n-th hottest pays for the n-th coldest. A slot that may not move
        # is infinitely bad on its side, so its pair never gains.
        gain = np.take_along_axis(off, hot, 1) - self.min_gain
        gain -= _HYSTERESIS * np.take_along_axis(on, cold, 1)
        best = np.argsort(-gain, axis=None, kind="stable")
        pairs = zip(*np.unravel_index(best, gain.shape))
        return [
            (int(i), int(hot[i, j]), int(cold[i, j]))
            for i, j in pairs
            if gain[i, j] > 0
        ]


def row_checksums(parts: Sequence[torch.Tensor]) -> torch.Tensor:
    """A 64-bit checksum per expert over its rows in ``parts`` (``[n, bytes]``
    uint8 each), the same on the host and on the card. Sums of 4 KiB blocks,
    each times an odd weight of its position, modulo 2**64: any single flipped
    bit changes it, and so does a block in another place."""
    sums = []
    for part in parts:
        words = part.view(torch.int64)
        whole = words.shape[1] // _SUM_WORDS * _SUM_WORDS
        blocks = words[:, :whole].reshape(len(words), -1, _SUM_WORDS)
        sums += [blocks.sum(-1), words[:, whole:].sum(-1, keepdim=True)]
    joined = torch.cat(sums, 1)
    place = torch.arange(joined.shape[1], device=joined.device)
    return (joined * (place * 0x1E3779B97F4A7C15 * 2 + 1)).sum(1)


class ExpertCache:
    """The cache of one rank's tiered layers. :meth:`step` is called by EPLB's
    step hook, on the thread that enqueues the forward, between two steps.

    ``tiers``: per row of the model's load counts, the layer's tiers or None.
    ``ops``, ``copies`` and ``event`` stand in for the device in tests."""

    def __init__(
        self,
        tiers: "Sequence[ExpertTiers | None]",
        device: torch.device,
        ops: Any = None,
        copies: Any = None,
        event: Callable[[], Any] = torch.Event,
    ):
        from vllm.model_executor.layers.fused_moe.xpu_expert_tiers import _u8

        self.tiers = [t for t in tiers if t is not None]
        first = self.tiers[0]
        assert first.cache is not None
        self.options = options = first.cache
        shape = (first.num_local, first.num_fast)
        if any((t.num_local, t.num_fast) != shape for t in self.tiers):
            raise NotImplementedError("the expert cache needs layers of one size")
        self.num_global = first.num_global
        self.slot_global = np.array([t.slot_global for t in self.tiers])
        # The counts' rows and columns of each layer's slots.
        self._pick = (
            np.array([i for i, t in enumerate(tiers) if t is not None])[:, None],
            self.slot_global,
        )
        self.card = [[_u8(w) for w in t.fast_rows_tensors()] for t in self.tiers]
        self.host = [[_u8(w) for w in t.slow.values()] for t in self.tiers]
        self.expert_bytes = sum(w.shape[1] for w in self.host[0])
        self.ops = ops or TorchStreamOps.shared(device)
        if copies is None:
            from vllm.v1.kv_offload.cpu.l0copy import List

            copies = List(self.card[0][0].data_ptr(), 1)
        self.copies = copies
        self._event = event
        self.rows = CacheRows(
            len(self.tiers), *shape, options.spare_rows, self.ops.done
        )
        self.planner = SwapPlanner(
            len(self.tiers),
            shape[0],
            options.half_life,
            options.swaps_per_layer,
            options.min_gain,
        )
        self.checksums = self._load_checksums() if options.checksum else None
        self._lock = threading.Lock()  # the row state, between the two threads
        self._ready: list[Swap] = []  # copied and checked, not yet flipped
        self._counts: deque[Any] = deque()  # (step, event, counts, fast)
        self._posted = threading.Semaphore(0)  # one per entry of _counts
        self._free: queue.SimpleQueue[torch.Tensor] = queue.SimpleQueue()
        self._buffers = 0
        self._thread: threading.Thread | None = None
        self.failed = False
        self.steps = 0
        self.decode_tokens = 0
        self.stats = dict.fromkeys(
            ("calls", "hits", "swaps", "lag_steps", "lag_max", "dropped_steps",
             "checksum_failures", "plan_us"), 0
        )  # fmt: skip
        self._logged = (time.monotonic(), dict(self.stats))
        logger.info(
            "Expert cache: %d layers, %d of %d expert slots per layer on the card, "
            "%d spare rows per layer on each side (%.2f GiB), at most %d swaps "
            "per step (%d per layer) from a gain of %g calls, half-life %g steps, row checksums %s.",
            len(self.tiers),
            shape[1],
            shape[0],
            options.spare_rows,
            len(self.tiers) * options.spare_rows * self.expert_bytes / 2**30,
            options.swaps,
            options.swaps_per_layer,
            options.min_gain,
            options.half_life,
            "on" if options.checksum else "off",
        )

    def _load_checksums(self) -> np.ndarray:
        """Every slot's checksum, from the rows it was loaded into. The bytes of
        an expert never change, so each later copy is held against it."""
        out = []
        for tiers, card, host in zip(self.tiers, self.card, self.host):
            rows = [
                row_checksums([w[: tiers.num_fast] for w in card]).cpu(),
                row_checksums([w[: tiers.num_slow] for w in host]),
            ]
            out.append(torch.cat(rows))
        return torch.stack(out).numpy()

    # -- the step thread ----------------------------------------------------

    def step(self, load_pass: torch.Tensor) -> None:
        """Queue the step's counts for the planner (the caller clears them
        afterwards) and flip the swaps whose copies are done."""
        self.steps += 1
        tokens, self.decode_tokens = self.decode_tokens, 0
        # The first pass still holds the counts of the warm-up's dummy tokens,
        # for which EPLB takes no step.
        if tokens and self.steps > 1 and not self.failed:
            self._read(load_pass)
        self.flip()

    def _read(self, load_pass: torch.Tensor) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._run, name="expert-cache", daemon=True
            )
            self._thread.start()
            atexit.register(self.close)
        if not self._free.empty():
            host = self._free.get()
        elif self._buffers < _READBACKS:
            self._buffers += 1
            pin = PIN_MEMORY and load_pass.device.type != "cpu"
            host = torch.empty(load_pass.shape, dtype=load_pass.dtype, pin_memory=pin)
        else:
            self.stats["dropped_steps"] += 1
            return
        host.copy_(load_pass, non_blocking=True)
        event = self._event()
        event.record()
        self._post((self.steps, event, host, self.rows.fast))

    def _post(self, item: Any) -> None:
        self._counts.append(item)
        self._posted.release()

    def flip(self) -> None:
        if not self._ready:
            return
        with self._lock:
            swaps, self._ready = self._ready, []
            left = self.rows.finish(swaps)
        maps: list[torch.Tensor] = []
        values: list[np.ndarray] = []
        for layer in {s.layer for s in swaps}:
            maps += [self.tiers[layer].fast_map, self.tiers[layer].slow_map]
            values += self.rows.maps(layer, self.slot_global[layer], self.num_global)
        self.ops.compute_writes(maps, np.stack(values))
        self.rows.release(left, self.ops.record_compute())
        self.tiers[0].on_rows_written([])  # slow rows staged ahead are stale
        lags = [self.steps - s.step for s in swaps]
        self.stats["swaps"] += len(swaps)
        self.stats["lag_steps"] += sum(lags)
        self.stats["lag_max"] = max(self.stats["lag_max"], *lags)

    def close(self) -> None:
        """Let the copies in flight end and stop. Without this the process
        could exit under the copy engine."""
        thread, self._thread = self._thread, None
        if thread is not None:
            self.failed = True
            self._post(None)
            thread.join(10.0)

    # -- the planner's thread -----------------------------------------------

    def _run(self) -> None:
        try:
            while self._posted.acquire() and (item := self._counts.popleft()):
                self._plan(*item)
        except Exception:
            # The rows of a copy that failed are never handed out again, the
            # maps still point at the rows it read from.
            logger.exception("Expert cache: stopped; the experts stay where they are.")
            self.failed = True

    def _plan(self, step: int, event: Any, host: torch.Tensor, fast: Any) -> None:
        event.synchronize()
        start = time.perf_counter()
        counts = host.numpy()[self._pick]
        self._free.put(host)
        self.stats["calls"] += int(counts.sum())
        self.stats["hits"] += int(counts[fast].sum())
        self.planner.add(counts)
        # Steps are queued ahead, so entries of unfinished ones may wait here.
        newer = self._counts[0] if self._counts else None
        if self.failed or (newer is not None and newer[1].query()):
            return  # behind: decide on the newest counts only
        with self._lock:
            fast, busy = self.rows.fast, self.rows.busy.copy()
        # A flip meanwhile frees slots that are busy here, nothing else.
        swaps: list[Swap] = []
        for layer, hot, cold in self.planner.choose(fast, busy):
            if len(swaps) == self.options.swaps:
                break
            with self._lock:
                swap = self.rows.begin(layer, hot, cold, step)
            if swap is not None:  # else the layer's spare rows are in use
                swaps.append(swap)
        self.stats["plan_us"] = int((time.perf_counter() - start) * 1e6)
        self.move(swaps)
        self._log()

    def move(self, swaps: Sequence[Swap]) -> None:
        """Copy the swaps' experts both ways, check them and hand them to the
        step thread. One swap at a time: a wait for the whole device
        (torch.accelerator.synchronize) also waits for the copies submitted."""
        for swap in swaps:
            layer = swap.layer
            from_host, from_card = self.rows.row[layer, [swap.hot, swap.cold]].tolist()
            dst, src, sizes = [], [], []
            for card, host in zip(self.card[layer], self.host[layer]):
                size = card.shape[1]
                card_at, host_at = card.data_ptr(), host.data_ptr()
                dst += [card_at + swap.card_row * size, host_at + swap.host_row * size]
                src += [host_at + from_host * size, card_at + from_card * size]
                sizes += [size, size]
            self.copies.copy_async(dst, src, sizes, 0)
            # The row read from host memory is checked while the engine copies.
            hot_ok = self._intact(swap, swap.hot, from_host)
            self.copies.wait(0)
            cold_ok = self._intact(swap, swap.cold, swap.host_row)
            with self._lock:
                if hot_ok and cold_ok:
                    self._ready.append(swap)
                    continue
                # A bad source has no other copy: it stays where it is. A bad
                # new row costs nothing, the card still has the expert.
                movable = [swap.cold, swap.hot] if hot_ok else [swap.cold]
                self.rows.abandon(swap, movable)

    def _intact(self, swap: Swap, slot: int, host_row: int) -> bool:
        if self.checksums is None:
            return True
        rows = [w[host_row : host_row + 1] for w in self.host[swap.layer]]
        if int(row_checksums(rows)) == self.checksums[swap.layer, slot]:
            return True
        self.stats["checksum_failures"] += 1
        logger.error(
            "Expert cache: %s, expert slot %d: the checksum of host row %d is "
            "wrong (%s). Check the host's memory.",
            self.tiers[swap.layer].layer_name,
            slot,
            host_row,
            "the expert's only copy; restart to load it again"
            if slot == swap.hot
            else "a copy just written, not used",
        )
        return False

    # -- numbers --------------------------------------------------------------

    def state(self) -> dict[str, Any]:
        s = dict(self.stats)
        return {
            "failed": self.failed,
            "hit_share": round(s["hits"] / max(s["calls"], 1), 4),
            "bytes": 2 * s["swaps"] * self.expert_bytes,
            "lag_mean": round(s["lag_steps"] / max(s["swaps"], 1), 2),
            **s,
        }

    def _log(self) -> None:
        then, old = self._logged
        now = time.monotonic()
        if now - then < _LOG_EVERY_S:
            return
        new = dict(self.stats)
        self._logged = (now, new)
        d = {k: new[k] - old[k] for k in new}
        logger.info(
            "Expert cache: %.1f%% of the expert calls of the last %.0f s from the "
            "card, %d swaps (%.2f GiB), %.1f steps from count to flip, %d steps "
            "not counted, %d checksum failures since start.",
            100.0 * d["hits"] / max(d["calls"], 1),
            now - then,
            d["swaps"],
            2 * d["swaps"] * self.expert_bytes / 2**30,
            d["lag_steps"] / max(d["swaps"], 1),
            d["dropped_steps"],
            new["checksum_failures"],
        )
