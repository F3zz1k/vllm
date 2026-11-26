# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mamba state provenance, the worker's ledger (debug, off by default).

With ``B70_MAMBA_PROVENANCE`` set (see
`vllm/v1/core/sched/mamba_provenance.py` for its values) each rank keeps, per
physical KV block id, who last wrote the Mamba state it holds: the writer's
request, the token position the state summarizes, and the step, separately
for the recurrent (temporal) state and for the convolution window. Every
initial-state read of a step is checked against it before that step's writes
are applied:

* the block must hold a state written by this Mamba group (not a block
  freshly allocated, zeroed, released by a KV shrink, or last written by
  another group sharing the page);
* the state's position must be the reader's computed count (for the
  convolution window: its base plus the accepted-token offset the kernels
  apply);
* written by another request, the two requests' prefix-cache chain hashes at
  that position (shipped by the scheduler) must be equal.

What the ledger follows is what the kernels are handed: the decision inputs
of the align pre-copy and of the boundary postprocess
(`MambaSpecDecodeGPUContext.run_fused_precopy`, `run_fused_postprocess_align`:
src/dst columns, token bias, accepted counts, computed counts, read back from
the device), the aligned state indices every Mamba builder takes (read back
from the device), and, one group per step in rotation, the GDN / PLE
metadata tensors the XPU ``gdn_attention`` op and ``ple_conv`` receive,
compared with the aligned indices. Block ids per column come from a host
mirror of the per-request block tables (the scheduler output's block lists,
applied as the runner applies them); every step the device's aligned indices
are compared with that mirror, so a table the device holds differently from
the host's lists is a mismatch of its own. Prefill checkpoint blocks are
followed from each group's checkpoint offsets. It also counts pre-copy and
postprocess skips by reason, zero fills, copy-on-write copies and KV resizes
that touch blocks holding a state. It reads no state bytes: a kernel that
reads or writes a slot other than the one its indices name is outside what
it can see.

Read-backs are non-blocking copies into pinned buffers with an event; a
snapshot is checked once its event completes, at a later hook, in order;
nothing waits for the device unless 64 snapshots are queued. A mismatch gives
one rate-limited WARNING with ids and positions only (never token ids or
text); the counters are in the runtime control state
(``GET /runtime_control?only=mamba``). Requests admitted before the ledger
was armed are not followed.
"""

from __future__ import annotations

import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.mamba_provenance import provenance_mode

logger = init_logger(__name__)

# Block states.
PREARM, ALLOC, WRITTEN, ZEROED, RELEASED, EXTERNAL = range(6)
_STATE_NAMES = ("pre-arm", "allocated", "written", "zeroed", "released", "external")
_MAX_QUEUE = 64
_MAX_NAMES = 65536
_MAX_HASHED = 8192
_WARN_PER_MIN = 20


@dataclass
class GroupInfo:
    """One Mamba KV cache group as the ledger sees it."""

    group_id: int
    temporal: bool
    conv: bool


@dataclass
class _Snap:
    kind: str
    event: Any
    data: dict[str, Any]


def _host(t: torch.Tensor | None) -> torch.Tensor | None:
    """A host copy of `t`, valid once the current stream has reached here."""
    if t is None:
        return None
    if t.device.type == "cpu":
        return t.clone()
    out = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
    out.copy_(t, non_blocking=True)
    return out


def _record_event(device: torch.device) -> Any:
    if device.type == "cpu":
        return None
    event = torch.Event(device=device)
    event.record()
    return event


class _Table:
    """Host mirror of one request slot's block tables, [mamba groups,
    columns]. Like the runner's tables it is append-only: a new request
    overwrites its own columns and leaves a previous occupant's ids beyond
    them in place."""

    __slots__ = ("cols", "ids")

    def __init__(self, num_groups: int) -> None:
        self.ids = np.zeros((num_groups, 16), dtype=np.int64)
        self.cols = np.zeros(num_groups, dtype=np.int64)

    def put(self, gi: int, ids: list[int], overwrite: bool) -> None:
        start = 0 if overwrite else int(self.cols[gi])
        end = start + len(ids)
        if end > self.ids.shape[1]:
            grown = np.zeros(
                (self.ids.shape[0], max(end, 2 * self.ids.shape[1])), dtype=np.int64
            )
            grown[:, : self.ids.shape[1]] = self.ids
            self.ids = grown
        self.ids[gi, start:end] = ids
        self.cols[gi] = end

    def col(self, c: int) -> tuple[np.ndarray, np.ndarray]:
        """Block ids of column `c` in every group as the kernels load them
        (-1 outside the table's width), and where `c` is past the request's
        own columns (a stale id)."""
        if c < 0 or c >= self.ids.shape[1]:
            g = self.ids.shape[0]
            return np.full(g, -1, dtype=np.int64), np.zeros(g, dtype=bool)
        return self.ids[:, c].copy(), self.cols <= c

    def window(self, first: int, width: int) -> np.ndarray:
        out = np.zeros((self.ids.shape[0], width), dtype=np.int64)
        end = min(first + width, self.ids.shape[1])
        if end > first:
            out[:, : end - first] = self.ids[:, first:end]
        return out


class MambaProvenance:
    """The per-rank ledger. Built only when the switch is set."""

    def __init__(
        self,
        groups: list[GroupInfo],
        block_size: int,
        group_block_sizes: dict[int, int],
        num_blocks: int,
        num_spec: int,
        armed: bool,
        replayssm: bool = False,
    ) -> None:
        self.groups = groups
        self.gids = np.array([g.group_id for g in groups], dtype=np.int64)
        self.has_t = np.array([g.temporal for g in groups], dtype=bool)
        self.has_c = np.array([g.conv for g in groups], dtype=bool)
        self.gi_of = {g.group_id: i for i, g in enumerate(groups)}
        self.block_size = block_size
        self.group_block_sizes = group_block_sizes
        self.num_spec = num_spec
        self.replayssm = replayssm
        self.armed = False
        self.hash_block_size = 0
        self._queue: deque[_Snap] = deque()
        self._tables: dict[int, _Table] = {}
        self._slot_of: dict[str, int] = {}
        self._slot_name: dict[int, str] = {}
        self._names: OrderedDict[str, int] = OrderedDict()
        self._name_of: dict[int, str] = {}
        self._hashes: OrderedDict[str, list[int]] = OrderedDict()
        self._salts: dict[str, int] = {}
        self._external: dict[str, tuple[int, int]] = {}
        self._hit_at: dict[str, int] = {}
        self._warn_times: deque[float] = deque()
        self._suppressed = 0
        self._rotate = 0
        self.mismatches: deque[dict[str, Any]] = deque(maxlen=16)
        self._alloc(num_blocks)
        self._reset_counters()
        if armed:
            self.arm()

    # ------------------------------------------------------------ state

    _FIELDS = (
        ("grp", -1),
        ("t_rid", -1),
        ("t_pos", -1),
        ("t_step", 0),
        ("c_rid", -1),
        ("c_base", -1),
        ("c_span", 0),
        ("c_step", 0),
    )

    def _alloc(self, num_blocks: int) -> None:
        self.num_blocks = num_blocks
        self.st = np.full(num_blocks, PREARM, dtype=np.int8)
        for name, fill in self._FIELDS:
            setattr(self, name, np.full(num_blocks, fill, dtype=np.int64))

    def _grow(self, num_blocks: int, state: int) -> None:
        extra = num_blocks - self.num_blocks
        if extra <= 0:
            return
        self.st = np.concatenate([self.st, np.full(extra, state, np.int8)])
        for name, fill in self._FIELDS:
            arr = getattr(self, name)
            setattr(self, name, np.concatenate([arr, np.full(extra, fill, arr.dtype)]))
        self.num_blocks = num_blocks

    def _fit(self, blocks: np.ndarray) -> None:
        """An extensible cache can name blocks past the size first seen."""
        if blocks.size and int(blocks.max()) >= self.num_blocks:
            self._grow(max(int(blocks.max()) + 1, 2 * self.num_blocks), PREARM)

    def _reset_counters(self) -> None:
        self.step = 0
        self.counters: dict[str, int] = dict.fromkeys(
            (
                "steps",
                "reads",
                "hit_reads",
                "cross_request_ok",
                "cross_request_unverified",
                "prearm_unverified",
                "external_unverified",
                "external_loads",
                "untracked_rows",
                "mismatches",
                "precopy_copies",
                "precopy_skip_fresh",
                "precopy_skip_same_block",
                "precopy_skip_dst_le0",
                "precopy_skip_src_le0",
                "precopy_skip_dst_le0_reading",
                "precopy_skip_src_le0_reading",
                "post_copies",
                "post_skip_dst_le0",
                "post_skip_src_le0",
                "zero_fills",
                "zero_fills_state",
                "cow_copies",
                "cow_copies_state",
                "resize_events",
                "resize_state_blocks",
                "writes_to_null",
                "checkpoint_writes",
                "handoff_checks",
                "handoff_reordered",
                "queue_waits",
            ),
            0,
        )
        self.mismatch_kinds: dict[str, int] = {}

    def arm(self, reset: bool = True) -> None:
        self.flush()
        self._queue.clear()
        self.st[:] = PREARM
        self.grp[:] = -1
        self.t_rid[:] = -1
        self.c_rid[:] = -1
        if reset:
            self._reset_counters()
            self.mismatches.clear()
        self._tables.clear()
        self._slot_of.clear()
        self._slot_name.clear()
        self._hit_at.clear()
        self.armed = True
        logger.info(
            "Mamba provenance armed: %d blocks, %d Mamba groups, block %d.",
            self.num_blocks,
            len(self.groups),
            self.block_size,
        )

    def disarm(self) -> None:
        self.flush()
        self._queue.clear()
        self.armed = False
        logger.info("Mamba provenance disarmed: %s", self.summary())

    def summary(self) -> dict[str, Any]:
        return {
            "armed": self.armed,
            "counters": dict(self.counters),
            "mismatch_kinds": dict(self.mismatch_kinds),
        }

    def state(self) -> dict[str, Any]:
        self.flush()
        out = self.summary()
        out.update(
            {
                "mode": provenance_mode(),
                "num_blocks": self.num_blocks,
                "mamba_groups": len(self.groups),
                "block_size": self.block_size,
                "hash_block_size": self.hash_block_size,
                "tracked_requests": len(self._slot_of),
                "last_mismatches": list(self.mismatches),
                "block_states": {
                    _STATE_NAMES[s]: int((self.st == s).sum())
                    for s in range(len(_STATE_NAMES))
                },
            }
        )
        return out

    # ------------------------------------------------------------ names

    def _rid(self, name: str) -> int:
        rid = self._names.get(name)
        if rid is None:
            rid = len(self._name_of) + 1
            while rid in self._name_of:
                rid += 1
            self._names[name] = rid
            self._name_of[rid] = name
            if len(self._names) > _MAX_NAMES:
                _old, old_id = self._names.popitem(last=False)
                self._name_of.pop(old_id, None)
        return rid

    def _name(self, rid: int) -> str:
        return self._name_of.get(rid, f"#{rid}")

    def _chain(self, name: str, pos: int) -> int | None:
        hb = self.hash_block_size
        if hb <= 0 or pos <= 0 or pos % hb:
            return None
        hashes = self._hashes.get(name)
        idx = pos // hb - 1
        if hashes is None or idx >= len(hashes):
            return None
        return hashes[idx]

    # ------------------------------------------------------------ queue

    def _push(self, kind: str, device: torch.device | None, data: dict) -> None:
        event = None if device is None else _record_event(device)
        self._queue.append(_Snap(kind, event, data))
        self.drain()

    def drain(self) -> None:
        """Check what the device has finished, in order, without waiting
        (unless the queue is full)."""
        while self._queue:
            head = self._queue[0]
            if head.event is not None and not head.event.query():
                if len(self._queue) < _MAX_QUEUE:
                    return
                self.counters["queue_waits"] += 1
                head.event.synchronize()
            self._queue.popleft()
            getattr(self, "_do_" + head.kind)(**head.data)

    def flush(self) -> None:
        while self._queue:
            head = self._queue.popleft()
            if head.event is not None:
                head.event.synchronize()
            getattr(self, "_do_" + head.kind)(**head.data)

    # ------------------------------------------------------------ hooks

    def on_scheduler_output(
        self, scheduler_output: Any, slot_of: dict[str, int]
    ) -> None:
        """Host facts of one step, in the order the runner applies them:
        new and appended blocks (`slot_of`: the request slots the runner
        gave them), zero fills, CoW copies."""
        if not self.armed:
            return
        cached = scheduler_output.scheduled_cached_reqs
        names = [r.req_id for r in scheduler_output.scheduled_new_reqs]
        names += list(cached.req_ids)
        gone = set(scheduler_output.finished_req_ids or ())
        gone |= set(getattr(scheduler_output, "preempted_req_ids", None) or ())
        self._push(
            "sched",
            None,
            dict(
                update=getattr(scheduler_output, "mamba_provenance", None),
                slots={n: slot_of[n] for n in names if n in slot_of},
                gone=gone,
                new=[
                    (r.req_id, r.num_computed_tokens, r.block_ids)
                    for r in scheduler_output.scheduled_new_reqs
                ],
                cached=list(zip(cached.req_ids, cached.new_block_ids)),
                zero=list(scheduler_output.new_block_ids_to_zero or ()),
                cow=[
                    (c.src_block_id, c.dst_block_id)
                    for c in (scheduler_output.kv_cache_block_copies or ())
                ],
            ),
        )

    def snap_precopy(
        self,
        req_ids: list[str],
        idx_mapping: torch.Tensor,
        num_computed: torch.Tensor,
        src_col: torch.Tensor,
        dst_col: torch.Tensor,
        token_bias: torch.Tensor,
    ) -> None:
        """After `run_fused_precopy`: the inputs it ran on. The vectors are
        per request slot; `idx_mapping` maps batch rows to slots (-1: the
        kernel skips the row)."""
        if not self.armed or not req_ids:
            return
        n = len(req_ids)
        self._push(
            "precopy",
            idx_mapping.device,
            dict(
                req_ids=list(req_ids),
                idx=_host(idx_mapping[:n]),
                n=_host(num_computed),
                src=_host(src_col),
                dst=_host(dst_col),
                bias=_host(token_bias),
            ),
        )

    def snap_forward(
        self,
        req_ids: list[str],
        seq_lens: torch.Tensor,
        query_lens: np.ndarray,
        is_spec: np.ndarray | None,
        num_accepted: torch.Tensor | None,
        aligned: torch.Tensor,
        group_metadata: list[Any] | None = None,
    ) -> None:
        """Before the forward: what every Mamba group's kernels are handed.
        `aligned`: [groups, rows, 1 + num_spec] aligned state indices (batch
        rows); `group_metadata`: one metadata object per group, or None."""
        if not self.armed or not req_ids:
            return
        n = len(req_ids)
        handoff = None
        ckpts: list[tuple[int, list[int]]] = []
        if group_metadata:
            gi = self._rotate % len(group_metadata)
            self._rotate += 1
            md = group_metadata[gi]
            if md is not None:
                handoff = (gi, self._snap_metadata(md))
            for gi, md in enumerate(group_metadata):
                ckpt = getattr(md, "checkpoint", None)
                if ckpt is not None and ckpt.offsets is not None:
                    ckpts.append((gi, list(ckpt.offsets)))
        self._push(
            "forward",
            seq_lens.device,
            dict(
                req_ids=list(req_ids),
                seq_lens=_host(seq_lens[:n]),
                query_lens=np.asarray(query_lens[:n], dtype=np.int64).copy(),
                is_spec=None if is_spec is None else np.asarray(is_spec[:n]).copy(),
                na=None if num_accepted is None else _host(num_accepted[:n]),
                aligned=_host(aligned[:, :n]),
                handoff=handoff,
                ckpts=ckpts,
            ),
        )

    def snap_postprocess(
        self,
        num_rows: int,
        idx_mapping: torch.Tensor,
        accepted_snapshot: torch.Tensor,
        state_idx: torch.Tensor,
        new_num_computed: torch.Tensor,
    ) -> None:
        """After `run_fused_postprocess_align`: the inputs it decided on (the
        rows are named by their request slots)."""
        if not self.armed or not num_rows:
            return
        self._push(
            "post",
            idx_mapping.device,
            dict(
                idx=_host(idx_mapping[:num_rows]),
                na=_host(accepted_snapshot),
                src=_host(state_idx),
                nn=_host(new_num_computed),
            ),
        )

    def on_resize(self, old_blocks: int, new_blocks: int) -> None:
        """A KV cache shrink or grow: blocks at or above the smaller size lose
        their bytes (released, or mapped fresh)."""
        if not self.armed:
            return
        self._push("resize", None, dict(old=old_blocks, new=new_blocks))

    # ------------------------------------------------------------ metadata

    def _snap_metadata(self, md: Any) -> dict[str, Any]:
        """The index tensors of one group's metadata, as the XPU GDN op and
        ple_conv read them."""
        out: dict[str, Any] = {"type": type(md).__name__}
        for name in (
            "spec_state_indices_tensor",
            "non_spec_state_indices_tensor",
            "state_indices_tensor",
            "has_initial_state",
            "num_accepted_tokens",
        ):
            t = getattr(md, name, None)
            if isinstance(t, torch.Tensor):
                out[name] = _host(t)
        out["has_spec"] = getattr(md, "spec_sequence_masks", None) is not None
        return out

    # ------------------------------------------------------------ apply

    def _mark(self, blocks: np.ndarray, state: int, group: int) -> None:
        blocks = blocks[blocks > 0]
        if not blocks.size:
            return
        self._fit(blocks)
        self.st[blocks] = state
        self.grp[blocks] = group
        self.t_rid[blocks] = -1
        self.c_rid[blocks] = -1

    def _holds_state(self, blocks: np.ndarray) -> np.ndarray:
        return (self.st[blocks] == WRITTEN) & np.isin(self.grp[blocks], self.gids)

    def _table(self, slot: int) -> _Table:
        table = self._tables.get(slot)
        if table is None:
            table = self._tables[slot] = _Table(len(self.groups))
        return table

    def _do_sched(self, update, slots, gone, new, cached, zero, cow) -> None:
        if update is not None:
            self.hash_block_size = update.hash_block_size
            self._salts.update(update.salts)
            self._external.update(getattr(update, "external", None) or {})
            for name, (start, values) in update.hashes.items():
                held = self._hashes.get(name)
                if start == 0 or held is None:
                    held = []
                del held[start:]
                held.extend(values)
                self._hashes[name] = held
                self._hashes.move_to_end(name)
            while len(self._hashes) > _MAX_HASHED:
                self._hashes.popitem(last=False)
        for name in gone:
            slot = self._slot_of.pop(name, None)
            if slot is not None and self._slot_name.get(slot) == name:
                del self._slot_name[slot]
        for name, computed, block_ids in new:
            if computed > 0:
                self._hit_at[name] = computed
            else:
                self._hit_at.pop(name, None)
            ext = self._external.pop(name, None)
            slot = slots.get(name)
            table = None
            if slot is not None:
                self._slot_of[name] = slot
                self._slot_name[slot] = name
                table = self._table(slot)
            for gid, ids in enumerate(block_ids):
                gi = self.gi_of.get(gid)
                if gi is not None and table is not None:
                    table.put(gi, list(ids), overwrite=True)
                bs = self.group_block_sizes.get(gid, self.block_size)
                fresh = np.asarray(ids[computed // bs :], dtype=np.int64)
                self._mark(fresh, ALLOC, gid)
                if ext is not None:
                    # Written by the KV connector's load, not by a kernel.
                    loaded = np.asarray(ids[ext[0] // bs : computed // bs])
                    self._mark(loaded.astype(np.int64), EXTERNAL, gid)
                    if gid in self.gi_of:
                        self.counters["external_loads"] += int((loaded > 0).sum())
        for name, block_ids in cached:
            if block_ids is None:
                continue
            slot = self._slot_of.get(name)
            table = None if slot is None else self._table(slot)
            for gid, ids in enumerate(block_ids):
                if not ids:
                    continue
                gi = self.gi_of.get(gid)
                if gi is not None and table is not None:
                    table.put(gi, list(ids), overwrite=False)
                self._mark(np.asarray(ids, dtype=np.int64), ALLOC, gid)
        if zero:
            blocks = np.asarray(zero, dtype=np.int64)
            blocks = blocks[blocks > 0]
            self._fit(blocks)
            self.counters["zero_fills"] += int(blocks.size)
            self.counters["zero_fills_state"] += int(self._holds_state(blocks).sum())
            self.st[blocks] = ZEROED
            self.t_rid[blocks] = -1
            self.c_rid[blocks] = -1
        if cow:
            pairs = np.asarray(cow, dtype=np.int64).reshape(-1, 2)
            pairs = pairs[(pairs > 0).all(axis=1)]
            self._fit(pairs.reshape(-1))
            src, dst = pairs[:, 0], pairs[:, 1]
            self.counters["cow_copies"] += int(len(pairs))
            self.counters["cow_copies_state"] += int(self._holds_state(src).sum())
            # A CoW copy copies every layer's page: the whole entry moves.
            self.st[dst] = self.st[src]
            for name, _ in self._FIELDS:
                arr = getattr(self, name)
                arr[dst] = arr[src]

    def _copy_state(
        self,
        kind: str,
        table: _Table,
        src: int,
        dst: int,
        bias: int,
        reading: bool,
        name: str,
    ) -> None:
        """`_copy_mamba_state_block` over every group of one row: temporal
        bt[src + bias] -> bt[dst]; conv bt[src] shifted by bias -> bt[dst]."""
        d, d_stale = table.col(dst)
        tb = 0 if (kind == "precopy" and self.replayssm) else bias
        st_src, t_stale = table.col(src + tb)
        cs_src, c_stale = table.col(src)
        stale = (d_stale | t_stale | c_stale) & (d > 0)
        if stale.any():
            gi = int(np.nonzero(stale)[0][0])
            self._mismatch(
                "stale_column",
                gi,
                int(d[gi]),
                name,
                -1,
                f"{kind} columns src {src} (+{tb}) dst {dst} past the request's "
                f"{int(table.cols[gi])} columns",
            )
        ok_d = d > 0
        bad = int((~ok_d).sum())
        if bad:
            self.counters[f"{kind}_skip_dst_le0"] += bad
            if reading:
                self.counters["precopy_skip_dst_le0_reading"] += bad
        do_t = self.has_t & ok_d
        if kind == "post" and self.replayssm:
            do_t[:] = False
        t_ok = do_t & (st_src > 0)
        c_ok = self.has_c & ok_d & (cs_src > 0)
        bad = int((do_t & (st_src <= 0)).sum()) + int(
            (self.has_c & ok_d & (cs_src <= 0)).sum()
        )
        if bad:
            self.counters[f"{kind}_skip_src_le0"] += bad
            if reading:
                self.counters["precopy_skip_src_le0_reading"] += bad
        self._fit(np.concatenate([d, st_src, cs_src]))
        s, dd = st_src[t_ok], d[t_ok]
        if s.size:
            self.st[dd] = self.st[s]
            self.grp[dd] = self.grp[s]
            self.t_rid[dd] = self.t_rid[s]
            self.t_pos[dd] = self.t_pos[s]
            self.t_step[dd] = self.t_step[s]
        s, dd = cs_src[c_ok], d[c_ok]
        if s.size:
            only_c = ~self.has_t[c_ok]
            self.st[dd[only_c]] = self.st[s[only_c]]
            self.grp[dd[only_c]] = self.grp[s[only_c]]
            span = self.c_span[s] - bias
            self.c_rid[dd] = np.where(span > 0, self.c_rid[s], -1)
            self.c_base[dd] = self.c_base[s] + bias
            self.c_span[dd] = np.maximum(span, 0)
            self.c_step[dd] = self.c_step[s]
        self.counters[f"{kind}_copies"] += int((t_ok | c_ok).sum())

    def _tracked(self, name: str, slot: int | None = None) -> _Table | None:
        """The slot table of a request admitted while armed, else None."""
        known = self._slot_of.get(name)
        if known is None or (slot is not None and slot != known):
            return None
        return self._tables.get(known)

    def _do_precopy(self, req_ids, idx, n, src, dst, bias) -> None:
        idx, n, src, dst, bias = (t.numpy() for t in (idx, n, src, dst, bias))
        for r, name in enumerate(req_ids):
            slot = int(idx[r])
            if slot < 0:
                continue
            s, d = int(src[slot]), int(dst[slot])
            if s < 0:
                self.counters["precopy_skip_fresh"] += 1
                continue
            if s == d:
                self.counters["precopy_skip_same_block"] += 1
                continue
            table = self._tracked(name, slot)
            if table is None:
                self.counters["untracked_rows"] += 1
                continue
            self._copy_state(
                "precopy", table, s, d, int(bias[slot]), bool(n[slot] > 0), name
            )

    def _do_post(self, idx, na, src, nn) -> None:
        idx, na, src, nn = (t.numpy() for t in (idx, na, src, nn))
        bs = self.block_size
        for slot in idx.tolist():
            name = self._slot_name.get(slot)
            if slot < 0 or name is None:
                continue
            new_computed = int(nn[slot])
            running = new_computed - int(na[slot]) + 1
            aligned = (new_computed // bs) * bs
            if aligned < running:
                continue
            bias = aligned - running
            dest = aligned // bs - 1
            s = int(src[slot])
            if s == dest and bias == 0:
                continue
            table = self._tracked(name, slot)
            if table is None:
                continue
            self._copy_state("post", table, s, dest, bias, False, name)

    def _do_resize(self, old, new) -> None:
        self.counters["resize_events"] += 1
        lo, hi = min(old, new), max(old, new)
        if hi > self.num_blocks:
            self._grow(hi, RELEASED)
        held = (self.st[lo:hi] == WRITTEN) & np.isin(self.grp[lo:hi], self.gids)
        self.counters["resize_state_blocks"] += int(held.sum())
        self.st[lo:hi] = RELEASED
        self.grp[lo:hi] = -1
        if new < old:
            # forget_block_ids_from: the runner's tables stop naming them.
            for table in self._tables.values():
                table.ids[table.ids >= new] = 0

    # ------------------------------------------------------------ forward

    def _do_forward(
        self, req_ids, seq_lens, query_lens, is_spec, na, aligned, handoff, ckpts
    ) -> None:
        self.step += 1
        self.counters["steps"] += 1
        seq_lens = seq_lens.numpy().astype(np.int64)
        aligned = aligned.numpy().astype(np.int64)
        self._fit(aligned.reshape(-1))
        na = None if na is None else na.numpy().astype(np.int64)
        rows = len(req_ids)
        q = query_lens
        n = seq_lens - q
        spec = np.zeros(rows, dtype=bool) if is_spec is None else is_spec.astype(bool)
        width = aligned.shape[2]
        tracked = [self._tracked(name) for name in req_ids]
        # The device's aligned indices against the host's block lists.
        for r, table in enumerate(tracked):
            if table is None:
                if q[r] > 0:
                    self.counters["untracked_rows"] += 1
                continue
            first = max((int(seq_lens[r]) - 1) // self.block_size, 0)
            want = table.window(first, width)
            got = aligned[:, r, :]
            if not np.array_equal(want, got):
                gi = int(np.nonzero((want != got).any(axis=1))[0][0])
                self._mismatch(
                    "table",
                    gi,
                    int(got[gi, 0]),
                    req_ids[r],
                    int(seq_lens[r]),
                    f"aligned {got[gi].tolist()} vs host table {want[gi].tolist()}",
                )
        if handoff is not None:
            self.counters["handoff_checks"] += 1
            self._check_handoff(handoff[0], handoff[1], req_ids, n, spec, na, aligned)
        # Reads, then writes, as one step of the kernels: every row and every
        # group at once.
        live = (q > 0) & np.array([t is not None for t in tracked], dtype=bool)
        acc = np.ones(rows, dtype=np.int64) if na is None else np.where(spec, na, 1)
        off = np.where(spec, acc - 1, 0)
        rr = np.nonzero(live & (n > 0))[0]
        if rr.size:
            hits = set()
            for r in rr.tolist():
                if self._hit_at.get(req_ids[r]) == int(n[r]):
                    self.counters["hit_reads"] += 1
                    self._hit_at.pop(req_ids[r], None)
                    hits.add(r)
            self.counters["reads"] += len(self.groups) * int(rr.size)
            self._check_reads(req_ids, rr, n, off, aligned, hits)
        wr = np.nonzero(live)[0]
        if wr.size:
            self._apply_writes(req_ids, wr, n, q, spec, aligned)
        for gi, offsets in ckpts:
            self._apply_checkpoints(gi, offsets, req_ids, seq_lens, q, spec, tracked)

    def _apply_checkpoints(self, gi, offsets, req_ids, seq_lens, q, spec, tracked):
        """Prefill checkpoints: offsets are per non-spec row in decode-then-
        prefill order; the block is column cdiv(seq_len, block) - 2."""
        rows = [r for r in range(len(req_ids)) if not spec[r]]
        g = self.groups[gi]
        for i, offset in enumerate(offsets):
            if offset <= 0 or i >= len(rows):
                continue
            r = rows[i]
            table = tracked[r]
            if table is None:
                continue
            col = cdiv(int(seq_lens[r]), self.block_size) - 2
            blk = int(table.col(col)[0][gi])
            if blk <= 0:
                continue
            self._fit(np.array([blk]))
            pos = int(seq_lens[r]) - int(q[r]) + int(offset)
            rid = self._rid(req_ids[r])
            self.counters["checkpoint_writes"] += 1
            self.st[blk] = WRITTEN
            self.grp[blk] = g.group_id
            if g.temporal:
                self.t_rid[blk], self.t_pos[blk], self.t_step[blk] = rid, pos, self.step
            if g.conv:
                self.c_rid[blk], self.c_base[blk] = rid, pos
                self.c_span[blk], self.c_step[blk] = 1, self.step

    def _check_reads(self, req_ids, rr, n, off, aligned, hits) -> None:
        """The initial-state reads of rows `rr` in every group: recurrent
        state from slot `off`, conv window from slot 0 at offset `off`."""
        rids = np.array([self._rid(req_ids[r]) for r in rr.tolist()], dtype=np.int64)
        nn, oo = n[rr][None, :], off[rr][None, :]
        for kind, sel in (("temporal", self.has_t), ("conv", self.has_c)):
            if not sel.any():
                continue
            gis = np.nonzero(sel)[0]
            if kind == "temporal":
                b = aligned[gis[:, None], rr[None, :], off[rr][None, :]]
            else:
                b = aligned[gis[:, None], rr[None, :], 0]
            safe = np.where(b > 0, b, 0)
            ok = (b > 0) & (self.st[safe] == WRITTEN)
            ok &= self.grp[safe] == self.gids[gis][:, None]
            if kind == "temporal":
                wrid = self.t_rid[safe]
                ok &= (wrid >= 0) & (self.t_pos[safe] == nn)
            else:
                wrid = self.c_rid[safe]
                ok &= (wrid >= 0) & (self.c_base[safe] + oo == nn)
                ok &= oo < self.c_span[safe]
            cross = ok & (wrid != rids[None, :])
            if cross.any():
                _, js = np.nonzero(cross)
                pairs = np.unique(np.stack([wrid[cross], js]), axis=1)
                for w, j in pairs.T.tolist():
                    pos = int(n[rr[j]])
                    mine = self._chain(req_ids[rr[j]], pos)
                    theirs = self._chain(self._name(w), pos)
                    sel_w = cross[:, j] & (wrid[:, j] == w)
                    count = int(sel_w.sum())
                    if mine is None or theirs is None:
                        self.counters["cross_request_unverified"] += count
                    elif mine == theirs:
                        self.counters["cross_request_ok"] += count
                    else:
                        ok[:, j] &= ~sel_w
            if ok.all():
                continue
            a_idx, j_idx = np.nonzero(~ok)
            for a, j in list(zip(a_idx.tolist(), j_idx.tolist()))[:8]:
                r = int(rr[j])
                self._explain(
                    kind,
                    int(gis[a]),
                    int(b[a, j]),
                    req_ids[r],
                    int(n[r]),
                    int(off[r]),
                    r in hits,
                )

    def _apply_writes(self, req_ids, wr, n, q, spec, aligned) -> None:
        """What rows `wr` write: spec rows the recurrent state after token i
        into slot i and the conv window into slot 0; others both into slot 0."""
        width = aligned.shape[2]
        rids = np.array([self._rid(req_ids[r]) for r in wr.tolist()], dtype=np.int64)
        nw, qw, sw = n[wr], q[wr], spec[wr]
        i = np.arange(width)
        kmax = np.where(sw, np.minimum(qw, width), 1)
        smask = i[None, :] < kmax[:, None]  # [R, S]
        pos = np.where(sw[:, None], nw[:, None] + 1 + i[None, :], (nw + qw)[:, None])
        blocks = aligned[:, wr, :]  # [G, R, S]
        want_t = self.has_t[:, None, None] & smask[None]
        tm = want_t & (blocks > 0)
        slot0 = blocks[:, :, 0]
        conv_only = (self.has_c & ~self.has_t)[:, None]
        self.counters["writes_to_null"] += int((want_t & (blocks <= 0)).sum()) + int(
            (conv_only & (slot0 <= 0)).sum()
        )
        shape = blocks.shape
        tb = blocks[tm]
        self.st[tb] = WRITTEN
        self.grp[tb] = np.broadcast_to(self.gids[:, None, None], shape)[tm]
        self.t_rid[tb] = np.broadcast_to(rids[None, :, None], shape)[tm]
        self.t_pos[tb] = np.broadcast_to(pos[None], shape)[tm]
        self.t_step[tb] = self.step
        cm = self.has_c[:, None] & (slot0 > 0)
        cb = slot0[cm]
        shape0 = slot0.shape
        self.st[cb] = WRITTEN
        self.grp[cb] = np.broadcast_to(self.gids[:, None], shape0)[cm]
        self.c_rid[cb] = np.broadcast_to(rids[None, :], shape0)[cm]
        base = np.where(sw, nw + 1, nw + qw)
        span = np.where(sw, qw, 1)
        self.c_base[cb] = np.broadcast_to(base[None, :], shape0)[cm]
        self.c_span[cb] = np.broadcast_to(span[None, :], shape0)[cm]
        self.c_step[cb] = self.step
        if len(wr) > 1:
            rows_t = np.broadcast_to(np.arange(len(wr))[None, :, None], shape)[tm]
            rows_c = np.broadcast_to(np.arange(len(wr))[None, :], shape0)[cm]
            # One key per (block, row): a block under two keys had two writers.
            keys = np.unique(
                np.concatenate([tb, cb]) * len(wr) + np.concatenate([rows_t, rows_c])
            )
            uniq, counts = np.unique(keys // len(wr), return_counts=True)
            for blk in uniq[counts > 1][:4].tolist():
                gi = self.gi_of.get(int(self.grp[blk]), 0)
                self._mismatch(
                    "double_write",
                    gi,
                    blk,
                    self._name(int(self.t_rid[blk])),
                    int(self.t_pos[blk]),
                    "two rows wrote one block this step",
                )

    def _explain(self, kind, gi, blk, name, n, off, hit) -> None:
        if blk <= 0:
            self._mismatch("null_block", gi, blk, name, n, f"{kind} read")
            return
        st = int(self.st[blk])
        if st == EXTERNAL:
            self.counters["external_unverified"] += 1
            return
        if st == PREARM:
            if hit:
                self.counters["prearm_unverified"] += 1
                return
            self._mismatch(
                "unwritten", gi, blk, name, n, f"{kind}, bytes from before arm"
            )
            return
        if st != WRITTEN:
            self._mismatch(_STATE_NAMES[st], gi, blk, name, n, f"{kind} read")
            return
        if int(self.grp[blk]) != self.groups[gi].group_id:
            self._mismatch(
                "foreign_group",
                gi,
                blk,
                name,
                n,
                f"{kind}, last written by group {int(self.grp[blk])}",
            )
            return
        if kind == "temporal":
            wrid, wpos, wstep = (
                int(self.t_rid[blk]),
                int(self.t_pos[blk]),
                int(self.t_step[blk]),
            )
            span_ok = True
        else:
            wrid, wstep = int(self.c_rid[blk]), int(self.c_step[blk])
            wpos = int(self.c_base[blk]) + off
            span_ok = off < int(self.c_span[blk])
        if wrid < 0:
            self._mismatch("unwritten", gi, blk, name, n, f"{kind}, no writer")
            return
        writer = self._name(wrid)
        detail = f"{kind}, holds {wpos} by {writer} at step {wstep}"
        if wpos != n or not span_ok:
            self._mismatch("position", gi, blk, name, n, detail)
            return
        same_salt = self._salts.get(name) == self._salts.get(writer)
        self._mismatch(
            "chain", gi, blk, name, n, detail + ("" if same_salt else ", salts differ")
        )

    def _check_handoff(self, gi, h, req_ids, n, spec, na, aligned) -> None:
        """The metadata one group's XPU kernels get equals the aligned
        indices."""
        num_spec_rows = int(spec.sum()) if h["has_spec"] else 0
        if h["has_spec"]:
            spec_rows = np.nonzero(spec)[0]
            non_rows = np.nonzero(~spec)[0]
        else:
            spec_rows = np.zeros(0, dtype=np.int64)
            non_rows = np.arange(len(req_ids))

        def bad(what, got, want):
            self._mismatch(
                "handoff",
                gi,
                -1,
                req_ids[0],
                int(n[0]),
                f"{h['type']}.{what} {np.asarray(got).tolist()[:8]} "
                f"vs aligned {np.asarray(want).tolist()[:8]}",
            )

        t = h.get("spec_state_indices_tensor")
        if t is not None and num_spec_rows:
            got = t.numpy()[:num_spec_rows]
            if got.ndim == 2:
                want = aligned[gi, spec_rows, : got.shape[1]]
            else:
                want = aligned[gi, spec_rows, 0]
            if not np.array_equal(got, want):
                bad("spec_state_indices_tensor", got, want)
        for key in ("non_spec_state_indices_tensor", "state_indices_tensor"):
            t = h.get(key)
            if t is None or len(non_rows) == 0:
                continue
            got = t.numpy().reshape(t.shape[0], -1)[: len(non_rows), 0]
            want = aligned[gi, non_rows, 0]
            if len(got) == len(want) and not np.array_equal(got, want):
                if np.array_equal(np.sort(got), np.sort(want)):
                    # PLE lists non-spec decodes before prefills.
                    self.counters["handoff_reordered"] += 1
                else:
                    bad(key, got, want)
        t = h.get("num_accepted_tokens")
        if t is not None and num_spec_rows and na is not None:
            got = t.numpy()[:num_spec_rows]
            want = na[spec_rows]
            if not np.array_equal(got, want):
                bad("num_accepted_tokens", got, want)
        t = h.get("has_initial_state")
        if t is not None and len(non_rows):
            got = t.numpy()[: len(non_rows)].astype(bool)
            want = n[non_rows] > 0
            if len(got) == len(want) and not np.array_equal(got, want):
                bad("has_initial_state", got, want)

    # ------------------------------------------------------------ report

    def _mismatch(self, kind, gi, blk, name, pos, detail) -> None:
        group = self.groups[gi].group_id if 0 <= gi < len(self.groups) else -1
        self.counters["mismatches"] += 1
        self.mismatch_kinds[kind] = self.mismatch_kinds.get(kind, 0) + 1
        self.mismatches.append(
            {
                "kind": kind,
                "step": self.step,
                "group": group,
                "block": int(blk),
                "reader": name,
                "pos": int(pos),
                "detail": detail,
            }
        )
        now = time.monotonic()
        while self._warn_times and now - self._warn_times[0] > 60.0:
            self._warn_times.popleft()
        if len(self._warn_times) >= _WARN_PER_MIN:
            self._suppressed += 1
            return
        self._warn_times.append(now)
        suppressed, self._suppressed = self._suppressed, 0
        logger.warning(
            "Mamba provenance mismatch (%s): step %d group %d block %d, %s reads "
            "at %d; %s%s",
            kind,
            self.step,
            group,
            blk,
            name,
            pos,
            detail,
            f" ({suppressed} more suppressed)" if suppressed else "",
        )


# ---------------------------------------------------------------- wiring


def of_runner(runner: Any) -> MambaProvenance | None:
    return getattr(getattr(runner, "model_state", None), "provenance", None)


def notify_resize(runner: Any, old_blocks: int | None, new_blocks: int) -> None:
    pv = of_runner(runner)
    if pv is not None and old_blocks is not None and old_blocks != new_blocks:
        pv.on_resize(int(old_blocks), int(new_blocks))


def control_check(runner: Any, args: dict[str, Any]) -> str | None:
    """Why `mamba.provenance args` cannot apply on this rank, or None."""
    unknown = sorted(set(args) - {"on", "reset"})
    if unknown:
        return f"unknown mamba.provenance settings {unknown}; known: ['on', 'reset']"
    if not isinstance(args.get("on", True), bool):
        return "on must be true or false"
    if of_runner(runner) is None:
        return (
            "restart_required: the ledger is built at load when "
            "B70_MAMBA_PROVENANCE is set (1 = armed, standby = disarmed); "
            "this engine started without it, or has no prefix-cached Mamba groups"
        )
    return None


def control_apply(runner: Any, args: dict[str, Any]) -> tuple[bool, bool]:
    """Arm or disarm; returns (was armed, is armed)."""
    pv = of_runner(runner)
    assert pv is not None
    before = pv.armed
    if args.get("on", True):
        pv.arm(reset=bool(args.get("reset", True)))
    else:
        pv.disarm()
    return before, pv.armed


def control_state(runner: Any) -> dict[str, Any] | None:
    pv = of_runner(runner)
    return None if pv is None else pv.state()


def build_provenance(
    kv_cache_config: Any,
    ctx: Any,
    num_spec: int,
) -> MambaProvenance | None:
    """The ledger for a model state, or None when the switch is off."""
    mode = provenance_mode()
    if mode == "off":
        return None
    widths = ctx.state_conv_widths.tolist()
    owners = ctx.state_group_indices.tolist()
    groups = []
    for gi, gid in enumerate(ctx.mamba_group_ids):
        kinds = [w for w, o in zip(widths, owners) if o == gi]
        groups.append(
            GroupInfo(
                gid, temporal=any(w == 0 for w in kinds), conv=any(w > 0 for w in kinds)
            )
        )
    block_sizes = {
        gid: group.block_size
        for gid, group in enumerate(kv_cache_config.kv_cache_groups)
    }
    pv = MambaProvenance(
        groups,
        ctx.block_size,
        block_sizes,
        kv_cache_config.num_blocks,
        num_spec,
        armed=mode == "on",
        replayssm=ctx.replayssm is not None,
    )
    logger.info(
        "Mamba provenance (B70_MAMBA_PROVENANCE=%s): ledger built, %s; "
        "%d Mamba groups (%d recurrent + conv, %d conv only), block %d.",
        mode,
        "armed" if pv.armed else "standby until mamba.provenance on",
        len(groups),
        sum(g.temporal for g in groups),
        sum(g.conv and not g.temporal for g in groups),
        ctx.block_size,
    )
    return pv
