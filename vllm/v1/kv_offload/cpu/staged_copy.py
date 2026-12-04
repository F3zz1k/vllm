# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B70 KV offload copy machinery for gpu_worker.SingleDirectionOffloadingHandler:
the copy thread with its two lanes (ordered, settled), staged copies (one DMA
per page between the device and a pinned slot, CPU scatter or gather between
the slot and the arena on the copy thread) and a debug bounds check.

Kept out of gpu_worker.py so that file carries only hook lines. The handler
mixes StagedCopies in; the copy list (copy_list.py) drives the same methods on
a bare StagedCopies.

Device pages are named by pre-resolved device pointers (DevicePointers, one
per block and data ref), never by block ids, so nothing here needs the device
tensors."""

import os
import queue
import threading
import time
from collections import deque
from typing import Any, NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalPageMapping,
    CopyRun,
    DevicePointers,
)
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

logger = init_logger(__name__)

# Copy thread (2026-10-23): submit each transfer's copies from a background
# thread instead of the caller (the engine's forward thread). On XPU the pool's
# D2H path waits per descriptor and its H2D path does a CPU staging memcpy, both
# inside the copy call, so on the caller they block the forward for the whole
# copy. The caller still orders the copy after the compute stream (an event the
# thread waits for on the host), so the data copied is the same.
COPY_THREAD = os.environ.get("VLLM_KV_OFFLOAD_COPY_THREAD", "0") == "1"

# Debug (2026-10-31): check every canonical copy descriptor against the storage
# of the CPU tensor it was computed from before submitting it, so an address the
# copy engine would fault on raises here with the offending descriptor instead.
CHECK_BOUNDS = os.environ.get("VLLM_KV_OFFLOAD_CHECK_BOUNDS", "0") == "1"

# Staged canonical copies (2026-11-03). Under the canonical layout with TP > 1
# a rank's share of a canonical page is one fragment per token and head run
# (512 bytes per token at TP=2 on the 27B, 256 at TP=4), and the XPU batch copy
# issues one command per fragment: measured on a B70, 512-byte fragments move
# 0.06 GB/s device-to-registered-host (each waits, the registered arena reads
# as pageable) and 0.16 GB/s host-to-device. Staged, each local page moves as
# ONE contiguous command between the device and a pinned staging slot (6.6 GB/s
# D2H, 9.8 GB/s H2D measured) and the copy thread scatters or gathers the
# fragments between the slot and the arena with strided CPU copies (11 GB/s),
# double buffered so the CPU side of one batch overlaps the DMA of the next.
# Needs the copy thread (the CPU work runs there, never on the forward).
STAGED_COPY = os.environ.get("VLLM_KV_OFFLOAD_STAGED_COPY", "1") == "1"
STAGED_SLOT_BYTES = int(os.environ.get("VLLM_KV_OFFLOAD_STAGED_SLOT_MB", "64")) << 20
# Slots per lane form a ring of this many bytes, all enqueued at once: in the
# engine every copy also waits behind the compute stream's own per-step copies
# on the one copy engine, so a lane moves what it has enqueued once per forward
# step; a double buffer moved one slot per step. Slots are pinned lazily.
STAGED_RING_BYTES = int(os.environ.get("VLLM_KV_OFFLOAD_STAGED_RING_MB", "512")) << 20
_STAGED_RING = max(2, STAGED_RING_BYTES // max(STAGED_SLOT_BYTES, 1))
_STAGED_ALIGN = 4096
# Fragments at least this large (whole direct-layout pages) are copied one
# slice at a time instead of as rows of an indexed copy.
_STAGED_SLICE_BYTES = 64 << 10


class _StagedRef(NamedTuple):
    """One data ref's local page span and its fragment runs, for staged copies.
    `frags` groups the fragments by size: (size, offsets in the staged page,
    offsets in the canonical page), so a batch moves each size class with one
    indexed copy (one GIL-free op instead of one per run: per-run copies on
    the copy thread queued behind the forward thread for the GIL)."""

    tensor_idx: int
    span_lo: int
    span: int
    runs: tuple
    total_bytes: int
    mapping: CanonicalPageMapping
    frags: tuple


# A staged segment: (plan, device page pointers, CPU chunk ids). A batch item
# adds the first slot offset: (plan, device page pointers, CPU chunk ids, offset).
StagedSegment = tuple[_StagedRef, np.ndarray, np.ndarray]
StagedItem = tuple[_StagedRef, np.ndarray, np.ndarray, int]


def _rows_view(storage, dtype: torch.dtype, width: int) -> torch.Tensor:
    """The whole storage as rows of `width` elements of `dtype`."""
    elt = torch.tensor([], dtype=dtype).element_size()
    rows = storage.nbytes() // (elt * width)
    return torch.tensor([], dtype=dtype).set_(storage, 0, (rows, width), (width, 1))


def _aligned_span(plan: _StagedRef) -> int:
    return -(-plan.span // _STAGED_ALIGN) * _STAGED_ALIGN


def _batch_bytes(batch: list[StagedItem]) -> int:
    """Slot bytes a staged batch needs."""
    plan, ptrs, _, off = batch[-1]
    return max(STAGED_SLOT_BYTES, off + (len(ptrs) - 1) * _aligned_span(plan) + plan.span)


def _identity_ref(ref: CanonicalKVCacheRef) -> CanonicalKVCacheRef:
    """A direct-layout ref as a one-run mapping: the whole page, same offset."""
    page = ref.page_size_bytes
    run = CopyRun(0, 0, page, 1, page, page)
    mapping = CanonicalPageMapping(page, page, (run,), 1, 0, False)
    return CanonicalKVCacheRef(
        tensor_idx=ref.tensor_idx, page_size_bytes=page, mapping=mapping
    )


def _staged_ref(ref: CanonicalKVCacheRef) -> "_StagedRef | None":
    """The ref's staged-copy plan: the local span its runs cover, which must be
    covered exactly (no gaps, no overlaps), else None (copy it unstaged)."""
    mapping = ref.mapping
    if mapping is None or not mapping.runs:
        return None
    intervals = []
    for run in mapping.runs:
        if run.local_stride < run.fragment_size and run.num_fragments > 1:
            return None
        for i in range(run.num_fragments):
            start = run.local_offset + i * run.local_stride
            intervals.append((start, start + run.fragment_size))
    intervals.sort()
    lo, hi = intervals[0][0], intervals[0][0]
    for start, end in intervals:
        if start != hi:
            return None  # a gap or an overlap: the span would copy foreign bytes
        hi = end
    total = sum(r.fragment_size * r.num_fragments for r in mapping.runs)
    by_size: dict[int, tuple[list, list]] = {}
    for run in mapping.runs:
        i = np.arange(run.num_fragments, dtype=np.int64)
        local, canon = by_size.setdefault(run.fragment_size, ([], []))
        local.append(run.local_offset - lo + i * run.local_stride)
        canon.append(run.canonical_offset + i * run.canonical_stride)
    frags = tuple(
        (size, np.concatenate(local), np.concatenate(canon))
        for size, (local, canon) in sorted(by_size.items())
    )
    return _StagedRef(
        ref.tensor_idx, lo, hi - lo, tuple(mapping.runs), total, mapping, frags
    )


def staged_plans(
    layer_refs_per_group: list[list[CanonicalKVCacheRef]],
    canonical_layout: bool,
    gpu_to_cpu: bool,
) -> "list[list[_StagedRef | None]] | None":
    """Per (group, ref) staged plans, or None when any ref cannot be staged
    (then every transfer takes the descriptor path). The direct
    (worker-private) layout stages too, as one whole-page run per ref:
    unstaged, each page copy into the registered arena waits, and each wait
    queues behind a forward step's copies."""
    refs = (
        layer_refs_per_group
        if canonical_layout
        else [[_identity_ref(ref) for ref in g] for g in layer_refs_per_group]
    )
    plans = [[_staged_ref(ref) for ref in g] for g in refs]
    stageable = all(
        p is not None or ref.mapping is None or not ref.mapping.runs
        for g, ps in zip(refs, plans)
        for ref, p in zip(g, ps)
    )
    logger.info(
        "KV offload %s: staged %s copies %s",
        "store" if gpu_to_cpu else "load",
        "canonical" if canonical_layout else "direct",
        "on" if stageable else "off (a ref has a non-contiguous local span)",
    )
    return plans if stageable else None


def check_descriptor_bounds(
    addrs: np.ndarray, sizes: np.ndarray, tensor: torch.Tensor, what: str
) -> None:
    """Raise when a descriptor on the CPU side lies outside the tensor's
    storage (VLLM_KV_OFFLOAD_CHECK_BOUNDS=1)."""
    storage = tensor.untyped_storage()
    lo = storage.data_ptr()
    hi = lo + storage.nbytes()
    bad = (addrs < lo) | (addrs + sizes.astype(np.uint64) > hi)
    if bad.any():
        i = int(np.argmax(bad))
        raise RuntimeError(
            f"KV offload CPU descriptor {i} of {what} lies outside its "
            f"storage: {int(addrs[i]):#x} + {int(sizes[i])} not in "
            f"[{lo:#x}, {hi:#x}), {int(bad.sum())} of {len(addrs)} bad"
        )


class _CopyThread:
    """One FIFO thread running submitted copy closures in order. A closure
    reports its own transfer failures; an exception escaping one stops the
    thread from running any later closure (error is then set)."""

    def __init__(self, name: str, device: torch.device | None) -> None:
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._device = device
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn) -> threading.Event:
        done = threading.Event()
        self._q.put((fn, done))
        return done

    def _run(self) -> None:
        if self._device is not None and self._device.type == "xpu":
            torch.xpu.set_device(self._device)
        while True:
            item = self._q.get()
            if item is None:
                return
            fn, done = item
            try:
                if self.error is None:
                    fn()
            except BaseException as e:  # noqa: BLE001
                logger.exception("KV offload copy thread failed")
                self.error = e
            finally:
                done.set()

    def stop(self) -> None:
        self._q.put(None)
        self._thread.join(timeout=60)


class StagedCopies:
    """Copy-thread lanes and staged copies, mixed into the offloading handler.

    Needs from the host class: gpu_to_cpu, cpu_tensors, _staged_refs and
    _swap_blocks_batch(src, dst, sizes, is_src_access_order_any=...)."""

    # Started on first use. Declared on the class so an instance built
    # without __init__ (copy_list, tests) still reads None.
    _copy_thread: "_CopyThread | None" = None
    _band_thread: "_CopyThread | None" = None
    _staged_refs: "list[list[_StagedRef | None]] | None" = None
    _copy_list: Any = None
    _copy_lane = "store"
    gpu_to_cpu: bool
    cpu_tensors: list[torch.Tensor]

    def _init_staged(self) -> None:
        # staging slots and their last events, per lane (ordered, settled)
        self._lane_slots: tuple[list[torch.Tensor], list[torch.Tensor]] = ([], [])
        self._lane_slot_events: tuple[list, list] = ([None, None], [None, None])

    def _staged_items(
        self, device_ptrs: DevicePointers, cpu_blocks: np.ndarray
    ) -> list[StagedSegment]:
        """Segments (plan, device page pointers, cpu chunks): the pages this
        rank copies, one segment per data ref in group and ref order; a store
        keeps only the pages this rank is elected to write. One block per
        chunk: device page i of a group pairs with the group's CPU chunk i."""
        assert self._staged_refs is not None
        segments: list[StagedSegment] = []
        cpu_offset = 0
        for g in iter_pointer_groups(device_ptrs, 1):
            cpu_ids = np.asarray(
                cpu_blocks[cpu_offset : cpu_offset + g.group_size], dtype=np.int64
            )
            cpu_offset += g.n_chunks
            for d, plan in enumerate(self._staged_refs[g.group_idx]):
                if plan is None:
                    continue
                start = g.dev_ptr_offset + d * g.group_size
                p_sel = np.asarray(
                    device_ptrs.ptrs[start : start + g.group_size], dtype=np.uint64
                )
                c_sel = cpu_ids
                mapping = plan.mapping
                if self.gpu_to_cpu and mapping.num_writers > 1:
                    mask = c_sel % mapping.num_writers == mapping.writer_index
                    p_sel, c_sel = p_sel[mask], c_sel[mask]
                if len(p_sel):
                    segments.append((plan, p_sel, c_sel))
        assert cpu_offset == len(cpu_blocks)
        return segments

    def _lane_thread(self, settled: bool, stream) -> _CopyThread:
        """The copy thread of a lane, started on first use."""
        name = "_band_thread" if settled else "_copy_thread"
        thread = getattr(self, name)
        if thread is None:
            kind = "d2h" if self.gpu_to_cpu else "h2d"
            thread = _CopyThread(
                f"kv-copy-{kind}{'-band' if settled else ''}",
                getattr(stream, "device", None),
            )
            setattr(self, name, thread)
        return thread

    def _stop_lane_threads(self) -> None:
        for name in ("_copy_thread", "_band_thread"):
            thread = getattr(self, name)
            if thread is not None:
                thread.stop()
                setattr(self, name, None)

    def _lane_error(self) -> BaseException | None:
        for thread in (self._copy_thread, self._band_thread):
            if thread is not None and thread.error is not None:
                return thread.error
        return None

    def _slot(self, idx: int, nbytes: int, settled: bool = False) -> torch.Tensor:
        slots = self._lane_slots[settled]
        events = self._lane_slot_events[settled]
        while len(slots) <= idx:
            slots.append(torch.empty(0, dtype=torch.int8))
        while len(events) <= idx:
            events.append(None)
        if slots[idx].numel() < nbytes:
            event = events[idx]
            if event is not None:
                event.synchronize()
                events[idx] = None
            nbytes = -(-nbytes // _STAGED_ALIGN) * _STAGED_ALIGN
            # the view cache keeps the old slot alive; rebuild it
            self.__dict__[f"_np_rows_cache{int(settled)}"] = {}
            slots[idx] = torch.empty(nbytes, dtype=torch.int8, pin_memory=True)
        return slots[idx]

    def _np_rows(
        self, tensor: torch.Tensor, size: int, settled: bool = False
    ) -> np.ndarray:
        """The tensor's whole storage as a numpy array of `size`-byte rows
        (8-byte elements when the size allows), cached per storage and lane."""
        storage = tensor.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes(), size)
        cache = self.__dict__.setdefault(f"_np_rows_cache{int(settled)}", {})
        view = cache.get(key)
        if view is None:
            elt = 8 if size % 8 == 0 else 1
            dtype = torch.int64 if elt == 8 else torch.int8
            view = cache[key] = _rows_view(storage, dtype, size // elt).numpy()
        return view

    def _staged_batches(self, segments: list[StagedSegment]) -> list[list[StagedItem]]:
        """Pack segments into slot-sized batches of (plan, device pointers, cpu
        chunks, first slot offset); page i of a piece sits at first offset +
        i * the plan's aligned span. A page larger than a slot is a batch alone."""
        batches: list[list[StagedItem]] = []
        batch: list[StagedItem] = []
        used = 0
        for plan, ptrs, c_ids in segments:
            step = _aligned_span(plan)
            start = 0
            while start < len(ptrs):
                fit = (STAGED_SLOT_BYTES - used) // step
                if fit <= 0:
                    if batch:
                        batches.append(batch)
                        batch, used = [], 0
                        continue
                    fit = 1
                end = min(len(ptrs), start + fit)
                batch.append((plan, ptrs[start:end], c_ids[start:end], used))
                used += (end - start) * step
                start = end
        if batch:
            batches.append(batch)
        return batches

    def _staged_dma(self, batch: list[StagedItem], slot: torch.Tensor) -> None:
        """One command per page between the device and the slot."""
        # device addresses can exceed int64: uint64 arithmetic throughout
        slot_base = np.uint64(slot.data_ptr())
        gpu_parts, host_parts, size_parts = [], [], []
        for plan, ptrs, _c, off in batch:
            step = np.uint64(_aligned_span(plan))
            n = len(ptrs)
            gpu_parts.append(ptrs.astype(np.uint64) + np.uint64(plan.span_lo))
            host_parts.append(
                slot_base + np.uint64(off) + np.arange(n, dtype=np.uint64) * step
            )
            size_parts.append(np.full(n, plan.span, dtype=np.uint64))
        gpu_side = np.concatenate(gpu_parts)
        host_side = np.concatenate(host_parts)
        sizes = np.concatenate(size_parts)
        src, dst = (gpu_side, host_side) if self.gpu_to_cpu else (host_side, gpu_side)
        self._swap_blocks_batch(  # type: ignore[attr-defined]
            torch.from_numpy(src),
            torch.from_numpy(dst),
            torch.from_numpy(sizes),
            is_src_access_order_any=not self.gpu_to_cpu,
        )

    def _staged_cpu(
        self, batch: list[StagedItem], slot: torch.Tensor, settled: bool = False
    ) -> None:
        """Scatter (store) or gather (load) the batch's fragments between the
        slot, laid out like the local pages, and the canonical arena rows: one
        numpy fancy copy per (fragment size, arena storage), the fragments
        being rows of a 2D view of each side. A fancy copy releases the GIL
        once; every torch call releases and retakes it, and on the copy thread
        each retake queues behind the forward thread. A class whose offsets are
        not all multiples of its size is copied run by run instead."""
        cpu_tensors = self.cpu_tensors
        classes: dict[tuple[int, int], tuple[torch.Tensor, list, list]] = {}
        slow = []
        big = []  # large fragments (whole pages): one slice copy each
        for plan, _p, c_ids, off in batch:
            cpu = cpu_tensors[plan.tensor_idx]
            step = _aligned_span(plan)
            offs = off + np.arange(len(c_ids), dtype=np.int64) * step
            rows = cpu.storage_offset() + c_ids * cpu.stride(0)
            for size, local, canon in plan.frags:
                local_abs = (offs[:, None] + local[None, :]).ravel()
                canon_abs = (rows[:, None] + canon[None, :]).ravel()
                if size >= _STAGED_SLICE_BYTES:
                    big.append((cpu, size, local_abs, canon_abs))
                    continue
                if (local_abs % size).any() or (canon_abs % size).any():
                    slow.append((plan, cpu, rows, offs))
                    continue
                key = (size, cpu.untyped_storage().data_ptr())
                entry = classes.setdefault(key, (cpu, [], []))
                entry[1].append(local_abs // size)
                entry[2].append(canon_abs // size)
        if big:
            stage1d = self._np_rows(slot, 1, settled).reshape(-1)
            for cpu, size, local_abs, canon_abs in big:
                arena1d = self._np_rows(cpu, 1, settled).reshape(-1)
                for lo, co in zip(local_abs.tolist(), canon_abs.tolist()):
                    arena_part = arena1d[co : co + size]
                    stage_part = stage1d[lo : lo + size]
                    if self.gpu_to_cpu:
                        arena_part[...] = stage_part
                    else:
                        stage_part[...] = arena_part
        for (size, _), (cpu, local_rows, canon_rows) in classes.items():
            stage2d = self._np_rows(slot, size, settled)
            arena2d = self._np_rows(cpu, size, settled)
            local_idx = np.concatenate(local_rows)
            canon_idx = np.concatenate(canon_rows)
            n = len(local_idx)
            first = int(local_idx[0])
            if int(local_idx[-1]) - first + 1 == n and (np.diff(local_idx) == 1).all():
                stage = stage2d[first : first + n]  # the slot holds them in order
                if self.gpu_to_cpu:
                    arena2d[canon_idx] = stage
                else:
                    np.take(arena2d, canon_idx, axis=0, out=stage)
            elif self.gpu_to_cpu:
                arena2d[canon_idx] = stage2d[local_idx]
            else:
                stage2d[local_idx] = arena2d[canon_idx]
        done = set()
        for plan, cpu, rows, offs in slow:
            if id(plan) in done:
                continue
            done.add(id(plan))
            for row, o in zip(rows.tolist(), offs.tolist()):
                local = slot.storage_offset() + o - plan.span_lo
                for run in plan.runs:
                    shape = (run.num_fragments, run.fragment_size)
                    canon = cpu.as_strided(
                        shape, (run.canonical_stride, 1), row + run.canonical_offset
                    )
                    stage = slot.as_strided(
                        shape, (run.local_stride, 1), local + run.local_offset
                    )
                    if self.gpu_to_cpu:
                        canon.copy_(stage)
                    else:
                        stage.copy_(canon)

    def _staged_run(
        self, segments: list[StagedSegment], stream, settled: bool = False
    ) -> None:
        """Runs on the copy thread inside the transfer stream, over a ring of
        _STAGED_RING slots. Store: the DMAs of up to a ring of batches are in
        flight while the oldest is scattered. Load: batches are gathered and
        their DMAs enqueued until the ring is full; a slot is refilled only
        once its previous DMA is done."""
        st = self.__dict__.setdefault(
            f"_staged_stats{int(settled)}", [0, 0, 0.0, 0.0, 0.0, 0.0, 0]
        )
        t_start = time.perf_counter()
        wait = cpu = 0.0
        batches = self._staged_batches(segments)
        if self.gpu_to_cpu:
            pending: deque = deque()
            last = len(batches) - 1
            for k, batch in enumerate(batches):
                slot = self._slot(k % _STAGED_RING, _batch_bytes(batch), settled)
                self._staged_dma(batch, slot)
                event = torch.Event()
                event.record(stream)
                pending.append((batch, slot, event))
                while len(pending) >= _STAGED_RING or (pending and k == last):
                    done_batch, done_slot, done_event = pending.popleft()
                    t0 = time.perf_counter()
                    done_event.synchronize()
                    t1 = time.perf_counter()
                    self._staged_cpu(done_batch, done_slot, settled)
                    wait += t1 - t0
                    cpu += time.perf_counter() - t1
        else:
            for k, batch in enumerate(batches):
                idx = k % _STAGED_RING
                slot = self._slot(idx, _batch_bytes(batch))
                event = self._lane_slot_events[False][idx]
                t0 = time.perf_counter()
                if event is not None:
                    event.synchronize()
                t1 = time.perf_counter()
                self._staged_cpu(batch, slot)
                wait += t1 - t0
                cpu += time.perf_counter() - t1
                self._staged_dma(batch, slot)
                event = torch.Event()
                event.record(stream)
                self._lane_slot_events[False][idx] = event
        now = time.perf_counter()
        st[0] += 1
        st[1] += len(batches)
        st[2] += now - t_start
        st[3] += wait
        st[4] += cpu
        if now - st[5] >= 30.0:
            st[5] = now
            logger.info(
                "KV offload staged %s%s: jobs=%d batches=%d wall=%.2fs "
                "slot_wait=%.2fs cpu=%.2fs (cumulative, copy thread)",
                "store" if self.gpu_to_cpu else "load",
                " (settled lane)" if settled else "",
                st[0],
                st[1],
                st[2],
                st[3],
                st[4],
            )
