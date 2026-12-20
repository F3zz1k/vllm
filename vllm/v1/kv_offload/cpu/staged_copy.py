# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B70 staged KV offload copies: one DMA per page between the device and a
pinned slot, then a CPU scatter or gather between the slot and the arena, all
on the copy thread of a ThreadedCopyEngine (engines/threaded.py).

StagedOffloadingHandler is the worker's SingleDirectionOffloadingHandler with
these copies; `staged_handler_factory` decides when the worker uses it. The
copy list (copy_list.py) drives the same StagedCopies methods on a bare
StagedCopies.

Device pages are named by pre-resolved device pointers (DevicePointers, one
per block and data ref), never by block ids, so nothing here needs the device
tensors."""

import os
import time
from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    BlockIDsLoadStoreSpec,
    CanonicalKVCacheRef,
    CanonicalPageMapping,
    CopyRun,
    DevicePointers,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch
from vllm.v1.kv_offload.cpu.engines.threaded import (
    ThreadedCopyEngine,
    ThreadedCopyStream,
)
from vllm.v1.kv_offload.cpu.worker import (
    SingleDirectionOffloadingHandler,
    Transfer,
)
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups

if TYPE_CHECKING:
    from vllm.v1.kv_offload.cpu.copy_list import CopyList
    from vllm.v1.kv_offload.cpu.endpoints.base import CPUEndpoint

logger = init_logger(__name__)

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
# Needs the copy thread (the CPU work runs there, never on the forward):
# VLLM_KV_OFFLOAD_COPY_THREAD=1.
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


class StagedCopies:
    """Staged copies, mixed into the offloading handler.

    Needs from the host class: gpu_to_cpu, cpu_tensors, _staged_refs and
    _swap_blocks_batch(src, dst, sizes, is_src_access_order_any=...)."""

    # Declared on the class so an instance built without __init__
    # (copy_list, tests) still reads None.
    _staged_refs: "list[list[_StagedRef | None]] | None" = None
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


class SharedCopyList:
    """The worker's copy list (copy_list.py, VLLM_KV_OFFLOAD_COPY_LIST=1),
    shared by its staged handlers and opened by the first staged transfer: the
    list needs an address on the worker's device, and a transfer names its
    device pages by pointer. Opening is retried no more once it failed."""

    def __init__(
        self,
        cpu_tensors: list[torch.Tensor],
        staged_refs: dict[bool, "list[list[_StagedRef | None]]"],
    ) -> None:
        self._cpu_tensors = cpu_tensors
        self._staged_refs = staged_refs
        self._opened = False
        self._list: CopyList | None = None

    def get(self, device_ptrs: DevicePointers) -> "CopyList | None":
        if not self._opened and len(device_ptrs.ptrs):
            from vllm.v1.kv_offload.cpu import copy_list

            self._opened = True
            try:
                self._list = copy_list.CopyList(
                    int(device_ptrs.ptrs[0]), self._cpu_tensors, self._staged_refs
                )
            except Exception:
                logger.exception(
                    "KV offload copy list did not open; copying through torch"
                )
        return self._list


class StagedOffloadingHandler(StagedCopies, SingleDirectionOffloadingHandler):
    """A handler whose transfers move each local page as one DMA through a
    pinned slot (see the module docstring), on its ThreadedCopyEngine's copy
    thread, through the worker's copy list when it has one.

    `copy_lane` names its lane on the copy list: store, load, expedited or
    band (settled stores, DevicePointers.settled)."""

    def __init__(
        self,
        *args: Any,
        cpu_tensors: list[torch.Tensor],
        staged_refs: "list[list[_StagedRef | None]]",
        copy_lane: str,
        copy_list: SharedCopyList | None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        assert isinstance(self._engine, ThreadedCopyEngine)
        self.gpu_to_cpu = self.device_to_cpu
        self.cpu_tensors = cpu_tensors
        self._staged_refs = staged_refs
        self._swap_blocks_batch = self._engine.config.copy_fn
        self._copy_lane = copy_lane
        self._shared_copy_list = copy_list
        self._settled = copy_lane == "band"
        self._init_staged()

    def transfer_async(
        self,
        job_id: int,
        device_ptrs: DevicePointers,
        cpu_spec: BlockIDsLoadStoreSpec,
    ) -> bool:
        if self._fatal is not None:
            return False
        cpu_blocks = cpu_spec.block_ids
        items = self._staged_items(device_ptrs, cpu_blocks)
        num_bytes = sum(plan.total_bytes * len(p) for plan, p, _ in items)
        stream = (
            self._stream_pool.pop() if self._stream_pool else self._engine.new_stream()
        )
        assert isinstance(stream, ThreadedCopyStream)
        # Host-side wait only (engines/threaded.py). No wait for the previous
        # transfer: the copy thread runs jobs in order and waits for each slot
        # it reuses, and make_compute_wait below waits for every job it names.
        if self._waits_for_compute:
            stream.wait_for_compute()
        shared = self._shared_copy_list
        copies = shared.get(device_ptrs) if shared is not None else None
        lane, settled = self._copy_lane, self._settled

        def copy(torch_stream: torch.Stream) -> None:
            if not items:
                return
            if copies is not None and not copies.failed:
                try:
                    copies.run(lane, device_ptrs, cpu_blocks)
                    return
                except Exception:
                    # Through torch from now on: slower, never wrong.
                    logger.exception(
                        "KV offload copy list failed; copying through torch"
                    )
                    copies.failed = True
            self._staged_run(items, torch_stream, settled)

        stream.run(copy)
        transfer = Transfer(
            job_id=job_id, stream=stream, num_bytes=num_bytes, batch=_NO_BATCH
        )
        self._job_transfers[job_id] = transfer
        self._transfers.append(transfer)
        return True

    def get_finished(self) -> list[TransferResult]:
        results = super().get_finished()
        # Staged transfers carry no descriptor batch, so none is pooled.
        self._buffer_pool.clear()
        return results

    def make_compute_wait(self, job_ids: set[int]) -> None:
        """Staged transfers are not chained, so every named job is waited for
        (the base handler waits for the newest only)."""
        for transfer in self._transfers:
            if transfer.job_id not in job_ids:
                continue
            try:
                transfer.stream.make_compute_wait()
            except Exception:
                logger.exception(
                    "KV offload %s compute wait failed for job %d; "
                    "waiting on the host",
                    self._direction_name,
                    transfer.job_id,
                )
                self.wait(job_ids)
                return


# The descriptor batch of a staged transfer: it has none.
_NO_BATCH = CopyBatch(
    src_ptrs=np.empty(0, dtype=np.uint64),
    dst_ptrs=np.empty(0, dtype=np.uint64),
    sizes=np.empty(0, dtype=np.uint64),
)


def staged_handler_factory(
    endpoint: "CPUEndpoint",
) -> Callable[..., SingleDirectionOffloadingHandler | None] | None:
    """For CPUOffloadingWorker: None when staged copies do not apply (off,
    several blocks per chunk, rows this process does not map, or a ref that
    cannot be staged), else a function that builds the staged handler of a
    lane from the base handler's keyword arguments, or returns None when the
    direction's engine has no copy thread (VLLM_KV_OFFLOAD_COPY_THREAD=1)."""
    cpu_tensors = getattr(endpoint, "cpu_tensors", None)
    if not STAGED_COPY or endpoint.blocks_per_chunk != 1 or cpu_tensors is None:
        return None
    refs = {
        device_to_cpu: staged_plans(
            endpoint.layer_refs_per_group, endpoint.canonical_layout, device_to_cpu
        )
        for device_to_cpu in (True, False)
    }
    store_refs, load_refs = refs[True], refs[False]
    if store_refs is None or load_refs is None:
        return None
    from vllm.v1.kv_offload.cpu import copy_list

    shared = (
        SharedCopyList(cpu_tensors, {True: store_refs, False: load_refs})
        if copy_list.ENABLED
        else None
    )

    def make(lane: str, **kwargs: Any) -> StagedOffloadingHandler | None:
        if not isinstance(kwargs["engine"], ThreadedCopyEngine):
            logger.warning_once(
                "Staged KV offload copies need the copy thread "
                "(VLLM_KV_OFFLOAD_COPY_THREAD=1); copying unstaged instead."
            )
            return None
        return StagedOffloadingHandler(
            **kwargs,
            cpu_tensors=cpu_tensors,
            staged_refs=refs[kwargs["device_to_cpu"]],
            copy_lane=lane,
            copy_list=shared,
        )

    return make
