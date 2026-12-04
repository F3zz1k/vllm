# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV offload copies on a copy list of our own (VLLM_KV_OFFLOAD_COPY_LIST=1,
XPU, staged copies).

On a B70 the UR adapter sends every queue's copies in a process through one
in-order ring on the copy engine, behind the forward's per-step output copies,
which wait on compute: each copy a lane waits for moves once per forward step
(bench/copy-hol: 2.9 GB/s in 64 MB pieces; restores ran at 0.66 GB/s under
agent load). An immediate command list created directly in Level Zero, in the
engine's own context, has a ring of its own and copies at the engine's rate
while the forward runs (bench/copy-ipc copyhol2: 11.2 GB/s, compute unchanged).

Each lane (store, load, expedited load, settled store) runs the staged copy
code (staged_copy.StagedCopies: _staged_items, _staged_batches, _staged_cpu,
_staged_dma) with its own pinned slots and events; only the device copies go
to the list. The worker keeps every fence and the lane order: a lane's copy
closure runs its job here. Each lane is driven by one copy thread only."""

import ctypes
import os
import threading
import time
from collections import deque

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import DevicePointers

logger = init_logger(__name__)

ENABLED = os.environ.get("VLLM_KV_OFFLOAD_COPY_LIST", "0") == "1"
# The worker's copy lanes: stores, loads, expedited loads (their own handler
# and thread) and settled (band) stores. A lane's slots are pinned on first use.
LANES = ("store", "load", "expedited", "band")
# Slots per lane: these copies are not paced by the forward, so a short ring
# keeps the copy engine busy (each slot is pinned host memory).
RING = int(os.environ.get("VLLM_KV_OFFLOAD_COPY_LIST_RING", "3"))


class CopyList:
    """The worker's lanes on one list (appends under a lock, each lane
    waits on its own events). `device_ptr` is any address on the worker's
    device (it picks the list's device and context)."""

    def __init__(self, device_ptr: int, cpu_tensors: list[torch.Tensor],
                 staged_refs: dict[bool, object]) -> None:
        from vllm.v1.kv_offload.cpu import l0copy
        from vllm.v1.kv_offload.cpu.staged_copy import STAGED_SLOT_BYTES

        l0 = l0copy.List(device_ptr, len(LANES) * RING)
        lock = threading.Lock()
        self._lanes = {
            name: _Lane(_is_store(name), staged_refs[_is_store(name)], cpu_tensors,
                        l0, lock, i * RING, RING, STAGED_SLOT_BYTES)
            for i, name in enumerate(LANES)
        }
        for name, lane in self._lanes.items():
            lane.name = name
        self.failed = False
        logger.info("KV offload copies on an own copy list (%d slots of %d MiB per lane)",
                    RING, STAGED_SLOT_BYTES >> 20)

    def run(self, lane: str, device_ptrs: DevicePointers, cpu_blocks: np.ndarray) -> None:
        self._lanes[lane].run(device_ptrs, cpu_blocks)


def _is_store(lane: str) -> bool:
    return lane in ("store", "band")


class _Lane:
    """One lane: the staged copy code on a bare StagedCopies, its own slots
    and events, copies on the shared list under a lock."""

    def __init__(self, gpu_to_cpu: bool, refs, cpu, l0, lock, first_event: int,
                 ring: int, slot_bytes: int) -> None:
        from vllm.v1.kv_offload.cpu.staged_copy import StagedCopies

        h = object.__new__(StagedCopies)
        h.gpu_to_cpu = gpu_to_cpu
        h._staged_refs = refs
        h.cpu_tensors = cpu
        h._swap_blocks_batch = self._swap  # type: ignore[attr-defined]
        self.h, self.l0, self.lock = h, l0, lock
        self.name = "store" if gpu_to_cpu else "load"
        self.events = list(range(first_event, first_event + ring))
        self.slot_bytes = slot_bytes
        self.slots: list[torch.Tensor | None] = [None] * ring
        self.armed = [False] * ring
        self._event = -1
        # jobs, batches, copies, bytes, wall, slot wait, cpu, dma issue (cumulative), last log
        self.stats = [0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def _slot(self, idx: int, nbytes: int) -> torch.Tensor:
        slot = self.slots[idx]
        if slot is None or slot.numel() < nbytes:
            if self.armed[idx]:
                self._wait(idx)
            size = max(nbytes, self.slot_bytes)
            ptr = self.l0.host_alloc(size)  # a larger page than a slot is rare: the old slot is kept
            buf = (ctypes.c_int8 * size).from_address(ptr)
            slot = self.slots[idx] = torch.frombuffer(buf, dtype=torch.int8)
        return slot

    def _swap(self, src, dst, sizes, **_) -> None:
        self.stats[2] += len(sizes)
        self.stats[3] += int(sizes.sum())
        with self.lock:
            self.l0.copy_async(dst.tolist(), src.tolist(), sizes.tolist(), self._event)

    def _dma(self, batch, idx: int, slot: torch.Tensor) -> None:
        t = time.perf_counter()
        self._event = self.events[idx]
        self.h._staged_dma(batch, slot)
        self.armed[idx] = True
        self.stats[7] += time.perf_counter() - t

    def _wait(self, idx: int) -> None:
        t = time.perf_counter()
        self.l0.wait(self.events[idx])
        self.armed[idx] = False
        self.stats[5] += time.perf_counter() - t

    def _cpu(self, batch, slot: torch.Tensor) -> None:
        t = time.perf_counter()
        self.h._staged_cpu(batch, slot)
        self.stats[6] += time.perf_counter() - t

    def run(self, device_ptrs: DevicePointers, cpu_blocks: np.ndarray) -> None:
        from vllm.v1.kv_offload.cpu.staged_copy import _batch_bytes

        h = self.h
        t_start = time.perf_counter()
        batches = h._staged_batches(h._staged_items(device_ptrs, cpu_blocks))
        ring = len(self.events)
        if h.gpu_to_cpu:
            pending: deque = deque()
            last = len(batches) - 1
            for k, batch in enumerate(batches):
                idx = k % ring
                slot = self._slot(idx, _batch_bytes(batch))
                self._dma(batch, idx, slot)
                pending.append((batch, idx, slot))
                while len(pending) >= ring or (pending and k == last):
                    done_batch, done_idx, done_slot = pending.popleft()
                    self._wait(done_idx)
                    self._cpu(done_batch, done_slot)
        else:
            for k, batch in enumerate(batches):
                idx = k % ring
                slot = self._slot(idx, _batch_bytes(batch))
                if self.armed[idx]:
                    self._wait(idx)
                self._cpu(batch, slot)
                self._dma(batch, idx, slot)
            for idx in range(ring):
                if self.armed[idx]:
                    self._wait(idx)
        st = self.stats
        now = time.perf_counter()
        st[0] += 1
        st[1] += len(batches)
        st[4] += now - t_start
        if now - st[8] >= 30.0:
            st[8] = now
            logger.info(
                "KV offload copy list %s: jobs=%d batches=%d copies=%d bytes=%.2fGB wall=%.2fs "
                "slot_wait=%.2fs cpu=%.2fs dma_issue=%.2fs (cumulative)",
                self.name, st[0], st[1], st[2], st[3] / 1e9,
                st[4], st[5], st[6], st[7],
            )
