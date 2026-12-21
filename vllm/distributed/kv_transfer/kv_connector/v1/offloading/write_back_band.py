# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""B70 write-back band of the offloading scheduler, and what rides on it.

Kept out of scheduler.py so that file carries only hook lines (the way
vllm/v1/core/answer_tail.py is kept out of the core): OffloadingConnectorScheduler
mixes WriteBackBand in, and HandoffBandStoreHandler replaces the upstream
hand-off store handler. Everything here is off unless VLLM_KV_WRITE_BACK=1,
except the batched pool lookups (lookup_results), which any manager with a
lookup_batch gets, and the per-request write_through flag.

Parts:
- the band: each step, the hashed GPU blocks near the head of the free queue
  (the next to be evicted) whose run the pool lacks are held, copied to the
  pool as whole conversations ("runs") and returned where they were in the
  queue, so the RAM tier extends VRAM rather than mirroring it;
- compute-time stores gated off while the band runs (write-through gate),
  except the aligned boundary hand-offs and the attention blocks there;
- flush on stop: a graceful stop writes every run still on the GPU;
- the prompt boundary junction on hybrid models;
- answer tails (enable_answer_tail_offload, vllm/v1/core/answer_tail.py):
  a finished turn's tail is its run's deepest restore point, and a follow-up
  that repeats its stop tokens restores it.
"""

import os
import time
from collections import Counter, OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
    TransferJob,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    _ConnectorMetricName,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    GroupOffloadConfig,
    RequestOffloadState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers import (
    OnHandoffStoreHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.store_triggers.base import (  # noqa: E501
    StoreJobSink,
)
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    StoreTrigger,
    get_offload_group_idx,
    make_offload_key,
)
from vllm.v1.kv_offload.flush_on_stop import flush_on_stop_sec

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
        OffloadingConnectorScheduler,
    )

logger = init_logger(__name__)

# Exclusive RAM tier (2026-10-23). Write-back band: each step, the hashed GPU
# blocks near the head of the free queue (the next to be evicted) that the pool
# does not hold yet are held, copied to the pool and released back to the queue
# head, so the pool receives what the GPU is about to drop. While the pool has
# fewer than WRITE_THROUGH_MIN_FREE of its chunks admissible (free, dead, or
# another class's idle runs), compute-time stores stop: new content reaches the
# pool only through the band, so the pool converges on holding what the GPU
# does not.
WRITE_BACK = os.environ.get("VLLM_KV_WRITE_BACK", "0") == "1"
# Longest a request waits for an answer-tail row still being written.
_TAIL_PENDING_WAIT_SEC = 10.0
# The band's lead (free-queue positions scanned) is WRITE_BACK_SCAN plus the
# blocks the GPU reuses in WRITE_BACK_LEAD_FACTOR measured copy latencies,
# capped at WRITE_BACK_SCAN_MAX.
WRITE_BACK_SCAN = int(os.environ.get("VLLM_KV_WRITE_BACK_SCAN", "256"))
WRITE_BACK_SCAN_MAX = int(os.environ.get("VLLM_KV_WRITE_BACK_SCAN_MAX", "4096"))
WRITE_BACK_LEAD_FACTOR = float(os.environ.get("VLLM_KV_WRITE_BACK_LEAD_FACTOR", "2.0"))
# Blocks held by copies in flight, also capped at WRITE_BACK_FREE_SHARE of the
# free blocks, so the band never starves allocation.
WRITE_BACK_MAX_HELD = int(os.environ.get("VLLM_KV_WRITE_BACK_MAX_HELD", "1024"))
WRITE_BACK_FREE_SHARE = float(os.environ.get("VLLM_KV_WRITE_BACK_FREE_SHARE", "0.5"))
# Bounded-wait variant (off by default): up to this many run members the GPU
# reuses in a step before the band copied them are copied out, and the step's
# forward waits for that copy instead of losing them.
WRITE_BACK_RESCUE = int(os.environ.get("VLLM_KV_WRITE_BACK_RESCUE", "0"))
# With recurrent state, end a prefill chunk at the last offload-chunk boundary
# inside the prompt (when no junction is set), so its state is handed off and a
# restore resumes there rather than up to a chunk earlier.
WRITE_BACK_PROMPT_BOUNDARY = (
    os.environ.get("VLLM_KV_WRITE_BACK_PROMPT_BOUNDARY", "1") == "1"
)
# A finished run's pins are dropped if it is not recorded within this long.
WRITE_BACK_PIN_S = 5.0
# A pinned run stays pinned until its store succeeds (a refusal is retried the
# next step), at most this long: the pins are GPU blocks taken from the queue.
WRITE_BACK_PIN_HOLD_S = float(os.environ.get("VLLM_KV_WRITE_BACK_PIN_HOLD_S", "30"))
# Bounds of the band's bookkeeping maps.
_STATE_SETS_MAX = 1 << 16
_POOL_HAS_MAX = 1 << 18
# Conversations ("runs") remembered for whole-run write-back.
WRITE_BACK_MAX_RUNS = 4096
# Older restore points a hybrid run keeps besides its deepest one (state keys,
# and the sliding window there): a break below the deepest point re-trims to
# one, and a branch or fan-out from earlier in the conversation restores there.
WRITE_BACK_KEEP_POINTS = int(os.environ.get("VLLM_KV_WRITE_BACK_KEEP_POINTS", "2"))
WRITE_THROUGH_MIN_FREE = float(os.environ.get("VLLM_KV_WRITE_THROUGH_MIN_FREE", "0.02"))
# With the band on, compute-time stores are off (2026-11-03, owner's decision:
# the RAM tier extends VRAM, it does not mirror it). Only the aligned boundary
# hand-offs stay at compute time. VLLM_KV_WRITE_BACK_MIRROR=1 restores the
# gate: mirror while the pool has WRITE_THROUGH_MIN_FREE admissible.
WRITE_BACK_MIRROR = os.environ.get("VLLM_KV_WRITE_BACK_MIRROR", "0") == "1"
# Aligned boundary hand-offs (a state, plus the attention block there, stored
# at compute time). With the band they duplicate what the GPU still holds,
# and the band can take the state from the GPU when the boundary is cached
# there; VLLM_KV_WRITE_BACK_HANDOFF=0 skips them (the junctions stay).
WRITE_BACK_HANDOFF = os.environ.get("VLLM_KV_WRITE_BACK_HANDOFF", "1") == "1"
_WRITE_BACK_REQ = "__kv_write_back__"
# The manager trigger of every band store: the band stores settled blocks, not
# a state about to be reused, so it is never a hand-off.
_BAND_TRIGGER = StoreTrigger.ON_COMPUTE
# Flush on stop (see vllm/v1/kv_offload/flush_on_stop.py): on a graceful stop
# every conversation still cached on the GPU is written to the pool as a whole
# restorable run, newest first, within this many seconds (0: off).
FLUSH_ON_STOP_SEC = flush_on_stop_sec()


def _holds_state(config: GroupOffloadConfig) -> bool:
    """A recurrent-state group (Mamba, gated delta net, short conv)."""
    return issubclass(config.manager_cls, MambaManager)


def answer_tail_config(
    vllm_config: Any, kv_cache_config: Any, blocks_per_chunk: int, kv_group_configs
) -> tuple[bool, tuple[int, ...]]:
    """SchedulerOffloadConfig's answer_tail_offload and tail_only_group_ids.

    A tail sits in the same block index of every group, so its rows need one
    block per chunk and one block size; they ride the band."""
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        get_tail_only_group_ids,
    )

    tail_flag = getattr(vllm_config.cache_config, "enable_answer_tail_offload", False)
    answer_tail_offload = (
        tail_flag
        and blocks_per_chunk == 1
        and len({c.tokens_per_block for c in kv_group_configs}) == 1
        and vllm_config.parallel_config.decode_context_parallel_size == 1
    )
    if tail_flag and not (answer_tail_offload and WRITE_BACK):
        logger.warning(
            "KV offloading: answer tails are not offloaded: they need one "
            "block per chunk, one block size, no DCP and VLLM_KV_WRITE_BACK=1."
        )
    tail_only = (
        get_tail_only_group_ids(vllm_config, kv_cache_config)
        if answer_tail_offload
        else ()
    )
    return bool(answer_tail_offload), tail_only


def lookup_results(
    manager: Any,
    keys: Iterable[OffloadKey],
    req_context: ReqContext,
    stop_at_miss: bool,
    lookup: Callable[[OffloadKey], LookupResult] | None = None,
) -> Iterator[tuple[OffloadKey, LookupResult]]:
    """Pair each key with its lookup result. A manager that answers many keys
    in one call (`lookup_batch`, e.g. the shared pool) gets one call per scan
    instead of one per key; with `stop_at_miss` it may stop after the first
    MISS, as a prefix scan would. Other managers are asked key by key, through
    `lookup` when given (the scheduler's metric-aware lookup)."""
    lookup_batch = getattr(manager, "lookup_batch", None)
    if lookup_batch is None:
        for key in keys:
            yield key, (
                lookup(key) if lookup is not None else manager.lookup(key, req_context)
            )
        return
    keys = list(keys)
    yield from zip(keys, lookup_batch(keys, req_context, stop_at_miss))


def lookup_batch(
    manager: Any, keys: Collection[OffloadKey], req_context: ReqContext
) -> list[LookupResult] | None:
    """A batching manager answers a whole sliding-window span in one call;
    None for any other, which keeps the lazy per-key lookups (a lookup may
    start promotions, so a scan that stops early must not look up keys it
    never reached)."""
    batch = getattr(manager, "lookup_batch", None)
    return None if batch is None else batch(list(keys), req_context, False)


class HandoffBandStoreHandler(OnHandoffStoreHandler):
    """The upstream hand-off handler, plus what the band needs of it: the
    states a hand-off finds or puts in the pool are noted, and with
    compute-time stores off (the band on) the attention blocks at each
    handed-off boundary are stored with it, so the run holds a complete
    boundary at once. VLLM_KV_WRITE_BACK_HANDOFF=0 skips the aligned hand-offs
    (partial tails are still stored: they exist only in the hand-off)."""

    band: "WriteBackBand"

    def _build_aligned_boundary_store_jobs(
        self,
        handoffs: dict[str, list[tuple[int, int, int]]],
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        band = self.band
        if WRITE_BACK and not WRITE_BACK_MIRROR and not WRITE_BACK_HANDOFF:
            band._wb_counts["handoff_skipped"] += sum(len(e) for e in handoffs.values())
            return
        super()._build_aligned_boundary_store_jobs(
            handoffs, req_states, _StateNotingSink(sink, band)
        )
        band._build_boundary_attention_jobs(
            handoffs, req_states, sink, self._events_tracker
        )


class _StateNotingSink:
    """A hand-off sink that tells the band of every state key the pool now
    holds (stored, or found present)."""

    def __init__(self, sink: StoreJobSink, band: "WriteBackBand") -> None:
        self._sink = sink
        self._band = band

    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        out = self._sink.prepare_store(keys, req_context, drain=drain)
        if out is not None and WRITE_BACK:
            self._band._note_states(keys)
        return out

    def __getattr__(self, name: str) -> Any:
        # The rest of the StoreJobSink protocol is the wrapped sink's.
        return getattr(self._sink, name)


class WriteBackBand:
    """Mixed into OffloadingConnectorScheduler (see the module docstring)."""

    def _init_write_back_band(self: "OffloadingConnectorScheduler") -> None:
        # Write-back band (see WRITE_BACK): the GPU block pool, the blocks each
        # write-back job holds, and the key each block was last written under.
        self._gpu_block_pool: Any = None
        self._wb_held: dict[int, list[Any]] = {}
        self._wb_written: dict[int, tuple[OffloadKey, float]] = {}
        # Finished requests' key chains: run tag (the request's last attention
        # key) -> keys root first, and key -> its newest run.
        self._run_keys: OrderedDict[OffloadKey, list[OffloadKey]] = OrderedDict()
        # The request's offload keys per group, kept per run so a run whose
        # chain broke (a member left the GPU uncopied) can be re-trimmed.
        self._run_by_group: dict[OffloadKey, list[list[OffloadKey]]] = {}
        # Run tag -> the prompt length its windows are sized for (a drafter's
        # window ends at the request's last token: read_window_in_chunks).
        self._run_tokens: dict[OffloadKey, int] = {}
        # Per run, the keys of its older restore points (see WRITE_BACK_KEEP_POINTS).
        self._run_extras: dict[OffloadKey, set] = {}
        self._key_run: dict[OffloadKey, OffloadKey] = {}
        self._write_through = True
        # A class with recurrent state restores only from a run holding every
        # state group at some boundary; a lone block can never be one.
        self._state_group_ids = frozenset(
            config.group_idx
            for config in self.config.kv_group_configs
            if _holds_state(config)
        )
        self._has_state_groups = bool(self._state_group_ids)
        # The full-attention group whose keys define a run's boundaries.
        self._chain_ref_group: int | None = next(
            (
                idx
                for idx, config in enumerate(self.config.kv_group_configs)
                if config.sliding_window_size_in_chunks is None
                and not _holds_state(config)
            ),
            None,
        )
        self._config_idx_by_group = {
            config.group_idx: idx
            for idx, config in enumerate(self.config.kv_group_configs)
        }
        # Tail-only groups follow the offloading groups in transfer specs.
        for idx, group_id in enumerate(self.config.tail_only_group_ids):
            self._config_idx_by_group[group_id] = len(self.config.kv_group_configs) + idx
        self._num_transfer_groups = len(self._config_idx_by_group)
        # Answer-tail keys of recorded runs -> the resume position they hold.
        self._tail_pos: dict[OffloadKey, int] = {}
        self._run_tails: dict[OffloadKey, list[OffloadKey]] = {}
        # Boundary block hash -> state groups the pool holds there.
        self._state_sets: OrderedDict[bytes, set[int]] = OrderedDict()
        # Keys known to have reached the pool (bounded; for accounting).
        self._pool_has: OrderedDict[OffloadKey, None] = OrderedDict()
        self._wb_inflight: set[OffloadKey] = set()
        self._wb_rescue: list[tuple[OffloadKey, OffloadKey, int, int]] = []
        # Run tag -> one of its keys, for runs whose GPU copy left this step:
        # touched in the pool once per step, so they become newest there.
        self._wb_left: dict[OffloadKey, OffloadKey] = {}
        # Finished runs pinned until the band copies them (see _pin_finished):
        # tag -> (pin time, [(key, block)]).
        self._wb_pinned: dict[OffloadKey, tuple[float, list[tuple[OffloadKey, Any]]]] = {}
        self._wb_pinned_ids: set[int] = set()
        self._wb_pinned_n = 0
        # job id -> (submit time, blocks); copy latency EWMA (s) and max.
        self._wb_submitted: dict[int, tuple[float, int]] = {}
        self._wb_latency = 0.2
        self._wb_latency_max = 0.0
        # GPU block reuse rate (blocks/s) from BlockPool.num_popped.
        self._wb_rate = 0.0
        self._wb_popped = 0
        self._wb_rate_at = time.monotonic()
        self._wb_lead = WRITE_BACK_SCAN
        self._wb_touching = False
        self._wb_counts: Counter = Counter()
        self._wb_counts_emitted: Counter = Counter()  # already on /metrics
        # Block id -> its free-queue predecessor when the band took it (None:
        # it was not in the queue), so its release puts it back where it was.
        self._wb_prev: dict[int, Any] = {}
        # Flush on stop: None -> "armed" (stop requested; this step records
        # the runs of requests the stop finished) -> "ready" -> "running"
        # (jobs submitted) -> "done" or "expired" (out of time: the engine
        # exits and the pool drops the unfinished stores).
        self._flush_state: str | None = None
        self._flush_t0 = 0.0
        self._flush_jobs: dict[int, tuple[int, int]] = {}  # job -> (run, blocks)
        self._flush_counts: Counter = Counter()

    # --- hooks called from scheduler.py ---

    def _gate_compute_store(
        self: "OffloadingConnectorScheduler", req_context: ReqContext
    ) -> PrepareStoreOutput | None:
        """With the write-through gate closed, a compute-time store of a request
        without write_through offers nothing: an empty output, so the handler
        advances past the chunks (the band writes them when the GPU is about to
        drop them). None lets the store through."""
        if self._write_through:
            return None
        req_status = self._req_status.get(req_context.req_id)
        if req_status is not None and req_status.write_through:
            return None
        return PrepareStoreOutput(
            keys_to_store=[], store_spec=LoadStoreSpec(), evicted_keys=[]
        )

    def _band_store_jobs(
        self: "OffloadingConnectorScheduler",
    ) -> dict[int, TransferJob]:
        """This step's band (or flush-on-stop) jobs."""
        if self._flush_state == "ready":
            return self._build_flush_jobs()
        if self._flush_state is None or self._flush_state == "armed":
            return self._build_write_back_jobs()
        return {}

    def _band_step_end(self: "OffloadingConnectorScheduler") -> None:
        if self._flush_state == "armed":
            self._flush_state = "ready"

    def _band_push_work(self: "OffloadingConnectorScheduler") -> bool | None:
        """has_pending_push_work while a flush on stop runs; None otherwise."""
        state = self._flush_state
        if state is None:
            return None
        if state in ("armed", "ready"):
            return True
        if state == "running":
            if not self._flush_jobs:
                self._flush_end("done")
            elif time.monotonic() - self._flush_t0 >= FLUSH_ON_STOP_SEC:
                self._flush_end("expired")
                return False
            else:
                return True
        if self._flush_state == "expired":
            return False
        return None

    def _band_job_done(
        self: "OffloadingConnectorScheduler", job_id: int, job_status: TransferJobStatus
    ) -> bool:
        """Complete a finished job of the band; False for any other job."""
        if job_status.req_id != _WRITE_BACK_REQ:
            return False
        if job_status.failed:
            logger.warning(
                "KV offload write-back job %d failed; dropping %d chunk(s)",
                job_id,
                len(job_status.keys),
            )
        self.manager.complete_store(
            job_status.keys,
            None,
            trigger=_BAND_TRIGGER,
            success=not job_status.failed,
        )
        self._complete_write_back(job_id, job_status.keys, not job_status.failed)
        if self._flush_jobs:
            self._flush_job_done(job_id)
        del self._job_statuses[job_id]
        return True

    def _band_note_completed(
        self: "OffloadingConnectorScheduler", job_status: TransferJobStatus
    ) -> None:
        """A request's store or load finished: what the pool now holds."""
        if not WRITE_BACK or job_status.failed:
            return
        if job_status.is_store:
            self._note_in_pool(job_status.keys)
            self._note_states(job_status.keys)
        else:
            # Exclusive pool: the run is now oldest there, but the
            # states it holds are what a restore at that boundary needs.
            self._note_states(job_status.keys)

    def _band_request_finished(
        self: "OffloadingConnectorScheduler", req_status: RequestOffloadState
    ) -> None:
        """request_finished, before the scheduler frees the request's blocks."""
        if WRITE_BACK and self._gpu_block_pool is not None:
            self._pin_finished(req_status)

    def _band_stats(self: "OffloadingConnectorScheduler") -> None:
        if not WRITE_BACK:
            return
        for event, n in self._wb_counts.items():
            if delta := n - self._wb_counts_emitted[event]:
                self._connector_stats.increase_counter(
                    _ConnectorMetricName.WRITE_BACK_EVENTS, delta, (event,)
                )
        self._wb_counts_emitted = Counter(self._wb_counts)

    def _band_reset(self: "OffloadingConnectorScheduler") -> None:
        """reset_cache: release every hold; forget what the pool held."""
        for job_id in list(self._wb_held):
            self._release_write_back(job_id)
        for tag in list(self._wb_pinned):
            self._unpin(tag)
        self._wb_prev.clear()
        self._wb_written.clear()
        self._wb_inflight.clear()
        self._wb_submitted.clear()
        self._wb_rescue.clear()
        self._flush_jobs.clear()
        self._pool_has.clear()
        self._state_sets.clear()

    def _pool_touch(
        self: "OffloadingConnectorScheduler", keys: list[OffloadKey], req_context: Any
    ) -> None:
        """Make keys newest in the pool (a manager without touch: nothing)."""
        touch = getattr(self.manager, "touch", None)
        if touch is not None:
            touch(keys, req_context)

    def _answer_tail_hit(
        self: "OffloadingConnectorScheduler",
        req_status: RequestOffloadState,
        complete_hit: int | None,
        max_num_new_tokens: int | None,
        readable_keys: set[OffloadKey],
    ) -> tuple[int | None, bool]:
        """_lookup: (tokens an answer tail lets the request load, or None;
        whether to defer the lookup for a tail still being written). The
        keys of a granted tail join `readable_keys`, the set the load commit
        checks (the lookup probe's)."""
        req_status.tail_key = None
        if (
            complete_hit is None
            or not self.config.answer_tail_offload
            or not req_status.req.tail_candidates
        ):
            return None, False
        return self._lookup_answer_tail(
            req_status, complete_hit, max_num_new_tokens, readable_keys
        )

    def _load_tail_only_groups(
        self: "OffloadingConnectorScheduler",
        req_status: RequestOffloadState,
        blocks: Any,
        num_cached_tokens: int,
        keys_to_load: list[OffloadKey],
        dst_block_ids: list[int],
        group_sizes: list[int],
        block_indices: list[int],
    ) -> None:
        """update_state_after_alloc: a resumed answer tail also loads the rows
        of the tail-only groups (the QSA ring), after the offloading groups."""
        if req_status.tail_key is None:
            return
        self._wb_counts["tail_restored"] += 1
        for group_id in self.config.tail_only_group_ids:
            ring = blocks.blocks[group_id]
            assert len(ring) == 1 and not ring[0].is_null
            keys_to_load.append(
                self._boundary_load_key(req_status, group_id, num_cached_tokens)
            )
            dst_block_ids.append(ring[0].block_id)
            group_sizes.append(1)
            block_indices.append(0)
            self._current_batch_write_candidate_block_ids.add(ring[0].block_id)

    def _build_boundary_attention_jobs(
        self: "OffloadingConnectorScheduler",
        handoffs: dict[str, list[tuple[int, int, int]]],
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
        events_tracker: Any,
    ) -> None:
        """With compute-time stores off, store the attention blocks at each
        boundary whose state was just handed off, so the run holds a complete
        boundary at once (a state-only run is unrestorable and is the first
        thing evicted) and the band adds the rest of the prefix later."""
        configs = self.config.kv_group_configs
        num_groups = len(configs)
        for req_id, entries in handoffs.items():
            req_status = req_states.get(req_id)
            if req_status is None or self._write_through or req_status.write_through:
                continue
            req = req_status.req
            max_boundary = req_status.num_offloadable_tokens(req.num_tokens)
            # The boundaries the hand-off handler offered (its own filter).
            boundaries = set()
            for group_idx, block_id, boundary in entries:
                config_idx = self._config_idx_by_group.get(group_idx)
                if config_idx is None or config_idx >= num_groups:
                    continue
                if (
                    block_id == 0
                    or boundary > max_boundary
                    or boundary % configs[config_idx].tokens_per_chunk != 0
                ):
                    continue
                boundaries.add(boundary)
            for boundary in sorted(boundaries):
                members = []
                for config_idx, (group_config, group_state) in enumerate(
                    zip(configs, req_status.group_states)
                ):
                    if _holds_state(group_config):
                        continue
                    tpc = group_config.tokens_per_chunk
                    if boundary % tpc != 0:
                        continue
                    # A sliding-window group stores the whole window a restore
                    # at the boundary reads: its earlier chunks leave the GPU
                    # once the decode passes them, before the band can copy the
                    # run.
                    window = group_config.load_window_size_in_chunks(boundary) or 1
                    for end in range(boundary, max(0, boundary - window * tpc), -tpc):
                        block_idx = end // group_config.tokens_per_block - 1
                        if not 0 <= block_idx < len(group_state.block_ids):
                            continue
                        block_id = group_state.block_ids[block_idx]
                        if block_id == 0:
                            continue
                        key = req_status.register_boundary_key(
                            group_config.group_idx, end
                        )
                        members.append(
                            (config_idx, group_config, block_id, block_idx, key)
                        )
                if not members:
                    continue
                store_output = sink.prepare_store(
                    [m[4] for m in members], req_status.make_req_context()
                )
                if store_output is None:
                    self._wb_counts["boundary_set_refused"] += 1
                    continue
                self._wb_counts["boundary_set_stored"] += 1
                chunk_by_key = dict(
                    zip(
                        store_output.keys_to_store,
                        store_output.store_spec.block_ids.tolist(),
                    )
                )
                for config_idx, group_config, block_id, block_idx, key in members:
                    chunk = chunk_by_key.get(key)
                    if chunk is None:
                        continue
                    group_sizes = [0] * num_groups
                    group_sizes[config_idx] = 1
                    block_indices = [0] * num_groups
                    block_indices[config_idx] = block_idx
                    sink.add_job(
                        req_id,
                        [key],
                        GPULoadStoreSpec(
                            [block_id],
                            group_sizes=group_sizes,
                            block_indices=block_indices,
                        ),
                        type(store_output.store_spec)([chunk]),
                        fenced_block_ids=[block_id],
                    )
                    events_tracker.record_store(
                        req,
                        group_config,
                        (block_idx + 1)
                        * group_config.tokens_per_block
                        // group_config.tokens_per_chunk
                        - 1,
                        key,
                    )

    # --- the band (moved from scheduler.py) ---

    def bind_gpu_block_pool(self, gpu_block_pool: Any) -> None:
        self._gpu_block_pool = gpu_block_pool
        if WRITE_BACK and hasattr(gpu_block_pool, "evict_listener"):
            gpu_block_pool.evict_listener = self._on_gpu_evict
            gpu_block_pool.revive_listener = self._on_gpu_revive

    def _write_through_enabled(self) -> bool:
        """Compute-time stores run unless the band is on and the pool is full
        (its class has under WRITE_THROUGH_MIN_FREE of its rows free)."""
        if not WRITE_BACK or self._gpu_block_pool is None:
            return True
        if not WRITE_BACK_MIRROR:
            return False
        free_fraction = getattr(self.manager, "pool_free_fraction", None)
        fraction = free_fraction() if free_fraction is not None else None
        return fraction is None or fraction >= WRITE_THROUGH_MIN_FREE

    def _run_tag(self, by_group: list[list[OffloadKey]]) -> OffloadKey | None:
        """A run's tag: the request's last attention key (its conversation)."""
        attn = next(
            (
                keys
                for idx, keys in enumerate(by_group)
                if keys
                and idx in self._full_attention_groups
                and not _holds_state(self.config.kv_group_configs[idx])
            ),
            None,
        )
        return attn[-1] if attn else None

    def _pin_finished(self, req_status: "RequestOffloadState") -> None:
        """Pin (one extra reference) the GPU blocks of a finishing request's
        run that the pool lacks, before the scheduler frees them. The run is
        recorded only at the end of the next schedule step, after that step's
        allocations, which under pressure reuse the freed blocks first: the
        run then broke and its conversation was lost (2026-11-04). The band
        copies a pinned run in its next step, whatever its budget."""
        by_group = [gs.offload_keys for gs in req_status.group_states]
        tag = self._run_tag(by_group)
        if tag is None or tag in self._wb_pinned:
            return
        pool = self._gpu_block_pool
        chain = self._finished_chain(req_status, by_group)[0]
        pins = []  # (key, block): a lookup-only alias block may carry no hash
        for key in chain:
            if key in self._pool_has or key in self._wb_inflight:
                continue
            found = pool.get_cached_block(
                BlockHash(bytes(key)[:-4]), [get_offload_group_idx(key)]
            )
            if found:
                pins.append((key, found[0]))
        if not pins:
            return
        if self._wb_pinned_n + len(pins) > WRITE_BACK_MAX_HELD:
            self._wb_counts["pin_over_cap"] += 1
            return
        pool.touch([block for _, block in pins])
        self._wb_pinned[tag] = (time.monotonic(), pins)
        self._wb_pinned_n += len(pins)
        self._wb_pinned_ids.update(block.block_id for _, block in pins)
        self._wb_counts["runs_pinned"] += 1

    def _unpin(self, tag: OffloadKey) -> None:
        """Drop a run's pins. A block left unreferenced returns to the free
        queue where freeing would have put it: the tail, the chain's end first,
        as vLLM frees a request's blocks (the band never shortens VRAM's hold)."""
        entry = self._wb_pinned.pop(tag, None)
        if entry is None:
            return
        queue = self._gpu_block_pool.free_block_queue
        self._wb_pinned_n -= len(entry[1])
        for _key, block in reversed(entry[1]):
            self._wb_pinned_ids.discard(block.block_id)
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                queue.append(block)

    def _record_run(self, req_status: "RequestOffloadState") -> None:
        """Name a finished request's run after its conversation (the request's
        last attention key): a manager that tags runs moves what the request
        stored into it; with the band on, remember what a restore of it reads
        (see _restore_chain) so the band can write exactly that, whole."""
        by_group = [gs.offload_keys for gs in req_status.group_states]
        tag = self._run_tag(by_group)
        if tag is None:
            return
        merge_tag = getattr(self.manager, "merge_tag", None)
        if merge_tag is not None:
            merge_tag(req_status.make_req_context(), tag)
        if not WRITE_BACK:
            return
        extras: set = set()
        chain, tail_pos = self._finished_chain(req_status, by_group, extras)
        self._drop_run(tag)
        if tail_pos:
            self._tail_pos.update(tail_pos)
            self._run_tails[tag] = list(tail_pos)
            self._wb_counts["tail_runs"] += 1
        elif self.config.answer_tail_offload and req_status.req.answer_tail:
            self._wb_counts["tail_not_held"] += 1
        if not chain:
            # Nothing a restore could read (no boundary with every state
            # group stored): never offered, so never refused every step.
            self._wb_counts["run_unrestorable_dropped"] += 1
            if not self._has_state_groups and self._wb_counts["run_unrestorable_dropped"] <= 3:
                self._log_unrestorable(by_group, req_status.req.num_prompt_tokens)
            return
        self._run_keys[tag] = chain
        self._run_extras[tag] = extras
        self._run_by_group[tag] = [list(keys) for keys in by_group]
        self._run_tokens[tag] = req_status.req.num_prompt_tokens
        for key in chain:
            self._key_run[key] = tag
        while len(self._run_keys) > WRITE_BACK_MAX_RUNS:
            self._drop_run(next(iter(self._run_keys)))

    def _log_unrestorable(
        self, by_group: list[list[OffloadKey]], request_tokens: int
    ) -> None:
        """Why a run without recurrent state has no restorable depth: per group
        its key count, chunk size and, at the deepest full-attention depth,
        how many window keys neither the pool nor the GPU holds."""
        configs = self.config.kv_group_configs
        ref = self._chain_ref_group
        depth = 0 if ref is None else len(by_group[ref]) * configs[ref].tokens_per_chunk
        missing = [
            k for k in self._point_keys(by_group, depth, request_tokens) if depth
            and k not in self._pool_has and not self._gpu_has(k)
        ]
        logger.warning(
            "Write-back band: run without recurrent state is unrestorable: "
            "ref group %s, depth %d, groups %s (group_idx:keys/tokens_per_chunk/"
            "window), %d of the window keys at that depth missing (first groups %s), "
            "GPU pool bound %s.",
            ref, depth,
            [
                f"{c.group_idx}:{len(k)}/{c.tokens_per_chunk}/"
                f"{c.sliding_window_size_in_chunks}"
                for c, k in zip(configs, by_group)
            ],
            len(missing),
            sorted({int.from_bytes(bytes(k)[-4:], "big") for k in missing})[:5],
            self._gpu_block_pool is not None,
        )

    def _finished_chain(
        self,
        req_status: "RequestOffloadState",
        by_group: list[list[OffloadKey]],
        extras: set | None = None,
    ) -> tuple[list[OffloadKey], dict[OffloadKey, int]]:
        """What a restore of a finished request's conversation reads, and the
        answer-tail keys in it with their resume position. The tail the core
        registered at the turn's end is the run's deepest restore point: its
        rows plus the chunks below it, merged into the aligned chain. Rows the
        conversation's previous record still owes the pool (busy on the GPU
        when it was stored, e.g. a tail the next turn was reading) are carried
        as older restore points, so a re-record never drops them."""
        have = lambda k: k in self._pool_has or self._gpu_has(k)  # noqa: E731
        chain = self._restore_chain(
            by_group,
            have=have,
            extras=extras,
            request_tokens=req_status.req.num_prompt_tokens,
        )
        tail_pos: dict[OffloadKey, int] = {}
        tail = req_status.req.answer_tail if self.config.answer_tail_offload else None
        if tail is not None:
            tail_hash, resume = tail
            span = self._tail_span(by_group, 0, resume, tail_hash)
            if span is not None and all(have(k) for k in span):
                seen = set(chain)
                chain = chain + [k for k in span if k not in seen]
                tail_pos = dict.fromkeys(self._tail_keys(tail_hash), resume)
        tag = self._run_tag(by_group)
        if self.config.answer_tail_offload and tag is not None:
            seen = set(chain)
            carried = [
                k
                for k in self._run_keys.get(tag, ())
                if k not in seen and k not in self._pool_has and self._gpu_has(k)
            ]
            chain = chain + carried
            if extras is not None:
                extras.update(carried)
            tail_pos.update(
                (k, self._tail_pos[k]) for k in carried if k in self._tail_pos
            )
        return chain, tail_pos

    def _tail_keys(self, tail_hash: BlockHash) -> list[OffloadKey]:
        """One row per group under the tail's own hash, tail-only groups last."""
        return [make_offload_key(tail_hash, g) for g in self._config_idx_by_group]

    def _tail_span(
        self,
        by_group: list[list[OffloadKey]],
        first_token: int,
        resume: int,
        tail_hash: BlockHash,
    ) -> list[OffloadKey] | None:
        """The keys a resume at ``resume`` reads above ``first_token``: the
        whole chunks below the tail's block (a window's worth for a sliding
        window group, none for a state group) and the tail's own rows, which
        hold the block at ``resume`` in every group. None when the request does
        not key those chunks. Both the band's chain and the lookup use it, so
        what is stored is what a restore asks for."""
        keys: list[OffloadKey] = []
        for idx, config in enumerate(self.config.kv_group_configs):
            tpc = config.tokens_per_chunk
            tail_idx = (resume - 1) // tpc
            if len(by_group[idx]) < tail_idx:
                return None
            if _holds_state(config):
                continue
            first = first_token // tpc
            params = config.manager_config.params
            if isinstance(params, SlidingWindowManager.Params):
                # The blocks the allocator keeps for a resume here
                # (SlidingWindowManager.get_num_skipped_tokens).
                skipped = (
                    resume - params.sliding_window + 1 - params.extra_retained_tokens
                )
                first = max(first, skipped // tpc)
            elif config.sliding_window_size_in_chunks is not None:
                window = config.load_window_size_in_chunks(resume) or tail_idx + 1
                first = max(first, tail_idx + 1 - window)
            keys.extend(by_group[idx][first:tail_idx])
        return keys + self._tail_keys(tail_hash)

    def _drop_run(self, tag: OffloadKey) -> None:
        for key in self._run_tails.pop(tag, ()):
            self._tail_pos.pop(key, None)
        old = self._run_keys.pop(tag, None)
        self._run_by_group.pop(tag, None)
        self._run_extras.pop(tag, None)
        self._run_tokens.pop(tag, None)
        if old is not None:
            for key in old:
                if self._key_run.get(key) == tag:
                    del self._key_run[key]

    def _run_members(self, tag: OffloadKey, config_idx_by_group: dict[int, int]):
        """The run's members the band can copy now: (key, block, config_idx,
        num_tokens) for every free GPU block of its chain not yet in the pool.
        A chain member that is neither on the GPU nor known in the pool broke
        the chain; the run is then re-trimmed to the deepest boundary below
        the break (what a restore can still read), or dropped when none is
        left, so the band never writes a chain no restore can use."""
        for _attempt in range(2):
            members, missing = [], []
            for run_key in self._run_keys[tag]:
                if run_key in self._wb_inflight:
                    continue
                found = self._storable_free_block(run_key, config_idx_by_group)
                if found is not None:
                    members.append((run_key, *found))
                elif run_key not in self._pool_has and not self._gpu_has(run_key):
                    missing.append(run_key)  # in use on the GPU is not missing
            extras = self._run_extras.get(tag, ())
            lost_points = [k for k in missing if k in extras]
            if lost_points:
                # An older restore point left the pool: forget it, keep the run.
                gone = set(lost_points)
                self._run_keys[tag] = [k for k in self._run_keys[tag] if k not in gone]
                extras.difference_update(gone)
                for key in lost_points:
                    if self._key_run.get(key) == tag:
                        del self._key_run[key]
                self._wb_counts["run_point_lost"] += 1
                missing = [k for k in missing if k not in gone]
            if not missing:
                return members
            by_group = self._run_by_group.get(tag)
            if by_group is None:
                break
            configs = self.config.kv_group_configs
            limit = None
            missing_set = set(missing)
            for idx, keys in enumerate(by_group):
                tpc = configs[idx].tokens_per_chunk
                for i, key in enumerate(keys):
                    if key in missing_set:
                        end = (i + 1) * tpc - 1  # usable depths end before it
                        limit = end if limit is None else min(limit, end)
                        break
            trimmed_extras: set = set()
            chain = self._restore_chain(
                by_group,
                limit=limit,
                have=lambda k: k in self._pool_has
                or self._storable_free_block(k, config_idx_by_group) is not None,
                extras=trimmed_extras,
                request_tokens=self._run_tokens.get(tag),
            )
            if not chain:
                break
            self._wb_counts["run_broken_trimmed"] += 1
            for key in self._run_keys[tag]:
                if self._key_run.get(key) == tag:
                    del self._key_run[key]
            self._run_keys[tag] = chain
            self._run_extras[tag] = trimmed_extras
            for key in chain:
                self._key_run[key] = tag
        self._wb_counts["run_broken_dropped"] += 1
        self._drop_run(tag)
        return []

    def _band_store_held(self) -> bool:
        """Whether a band store tells the pool the GPU still holds the run (its
        copy is a duplicate the pool may evict first). Not for a class with
        recurrent state: the GPU frees a boundary's state blocks two steps after
        writing them, so the pool's copy is the only one a restore can use, and
        evicting it first dropped whole live sessions (27B TP=4 24x100k, 19% of
        turns recomputed, 2026-11-06)."""
        return not self._has_state_groups

    def _note_state_stored(self, key: OffloadKey) -> None:
        """A recurrent-state key at a boundary is in the pool (stored or found
        present by a hand-off): remember its group under the boundary hash."""
        h = bytes(key)[:-4]
        groups = self._state_sets.get(h)
        if groups is None:
            groups = self._state_sets[h] = set()
            while len(self._state_sets) > _STATE_SETS_MAX:
                self._state_sets.popitem(last=False)
        else:
            self._state_sets.move_to_end(h)
        groups.add(get_offload_group_idx(key))
        self._note_in_pool([key])

    def _note_states(self, keys: Iterable[OffloadKey]) -> None:
        for key in keys:
            if get_offload_group_idx(key) in self._state_group_ids:
                self._note_state_stored(key)

    def _restore_chain(
        self,
        by_group: list[list[OffloadKey]],
        limit: int | None = None,
        have: Callable[[OffloadKey], bool] | None = None,
        extras: set | None = None,
        request_tokens: int | None = None,
    ) -> list[OffloadKey]:
        """The keys a restore of this conversation reads, root first.

        Without recurrent state that is every key. With it, a restore resumes
        only at a boundary whose state keys are all in the pool (they reach it
        only through the aligned hand-offs), so the chain is trimmed to the
        deepest such boundary d: full-attention keys up to d, the sliding
        window ending at d and the state keys at d. Empty when no boundary
        has its state stored. ``have`` also accepts a boundary whose state keys
        it reports present (on the GPU or in the pool): the GPU keeps the state
        of every cached boundary, so the band can copy it from there."""
        configs = self.config.kv_group_configs
        ref = self._chain_ref_group
        if not self._state_group_ids:
            if limit is not None:
                by_group = [
                    keys[: (limit + 1) // configs[idx].tokens_per_chunk]
                    for idx, keys in enumerate(by_group)
                ]
            if ref is None or all(
                c.sliding_window_size_in_chunks is None for c in configs
            ):
                n = max((len(k) for k in by_group), default=0)
                return [keys[i] for i in range(n) for keys in by_group if i < len(keys)]
            # Sliding window without recurrent state (SWA + full attention): a
            # restore at the full-attention depth reads only the window ending
            # there. Earlier window chunks leave the GPU unstored, so listing
            # them would break the run at its root.
            # The deepest depth whose window ``have`` reports present: the last
            # chunk may never be cached (a turn ending on a chunk boundary).
            ref_tpc = configs[ref].tokens_per_chunk
            for i in range(len(by_group[ref]) - 1, -1, -1):
                depth = (i + 1) * ref_tpc
                if have is None or all(
                    have(k) for k in self._point_keys(by_group, depth, request_tokens)
                ):
                    return self._chain_at_depth(by_group, depth, request_tokens)
            return []
        if ref is None or not by_group[ref]:
            return []
        ref_tpc = configs[ref].tokens_per_chunk
        # A restore at boundary d reads every group up to d (lookahead hashes
        # replaced the EAGLE/MTP drafter-chunk drop, vllm#66234).
        depth = 0
        for i in range(len(by_group[ref]) - 1, -1, -1):
            if limit is not None and (i + 1) * ref_tpc > limit:
                continue
            boundary = (i + 1) * ref_tpc
            groups = self._state_sets.get(bytes(by_group[ref][i])[:-4])
            if groups is not None and self._state_group_ids <= groups:
                depth = boundary
                break
            if have is not None and self._states_present(by_group, boundary, have):
                depth = boundary
                break
        if not depth:
            return []
        chain = self._chain_at_depth(by_group, depth, request_tokens)
        if WRITE_BACK_KEEP_POINTS > 0:
            seen = set(chain)
            kept = 0
            for i in range(depth // ref_tpc - 2, -1, -1):
                boundary = (i + 1) * ref_tpc
                groups = self._state_sets.get(bytes(by_group[ref][i])[:-4])
                if not (groups is not None and self._state_group_ids <= groups) and not (
                    have is not None and self._states_present(by_group, boundary, have)
                ):
                    continue
                for key in self._point_keys(by_group, boundary, request_tokens):
                    if key not in seen:
                        seen.add(key)
                        chain.append(key)
                        if extras is not None:
                            extras.add(key)
                kept += 1
                if kept >= WRITE_BACK_KEEP_POINTS:
                    break
        return chain

    def _chain_at_depth(
        self,
        by_group: list[list[OffloadKey]],
        depth: int,
        request_tokens: int | None = None,
    ) -> list[OffloadKey]:
        """The keys a restore at ``depth`` reads, root first: full attention up
        to depth, the sliding window ending there, and the state keys there."""
        per_group: list[tuple[int, int, int]] = []  # (first, end) chunk per group
        for idx, (config, keys) in enumerate(zip(self.config.kv_group_configs, by_group)):
            end = min(len(keys), depth // config.tokens_per_chunk)
            if end <= 0 or depth % config.tokens_per_chunk:
                per_group.append((0, 0, idx))
                continue
            if _holds_state(config):
                first = end - 1
            elif config.sliding_window_size_in_chunks is not None:
                window = config.read_window_in_chunks(depth, request_tokens) or end
                first = max(0, end - window)
            else:
                first = 0
            per_group.append((first, end, idx))
        n = max(end for _, end, _ in per_group)
        return [
            by_group[idx][i]
            for i in range(n)
            for first, end, idx in per_group
            if first <= i < end
        ]

    def _point_keys(
        self,
        by_group: list[list[OffloadKey]],
        boundary: int,
        request_tokens: int | None = None,
    ) -> list[OffloadKey]:
        """What a restore at ``boundary`` reads besides the attention prefix a
        deeper chain already holds: the state keys there and the sliding
        window ending there."""
        keys = []
        for idx, config in enumerate(self.config.kv_group_configs):
            tpc = config.tokens_per_chunk
            if boundary % tpc:
                continue
            end = min(len(by_group[idx]), boundary // tpc)
            if end <= 0:
                continue
            if _holds_state(config):
                keys.append(by_group[idx][end - 1])
            elif config.sliding_window_size_in_chunks is not None:
                window = config.read_window_in_chunks(boundary, request_tokens) or end
                keys.extend(by_group[idx][max(0, end - window):end])
        return keys

    def _states_present(
        self, by_group: list[list[OffloadKey]], boundary: int, have
    ) -> bool:
        """Whether every state group's key at ``boundary`` passes ``have``."""
        configs = self.config.kv_group_configs
        found = False
        for idx, config in enumerate(configs):
            if not _holds_state(config):
                continue
            tpc = config.tokens_per_chunk
            if boundary % tpc:
                return False
            j = boundary // tpc - 1
            if not 0 <= j < len(by_group[idx]) or not have(by_group[idx][j]):
                return False
            found = True
        return found

    def _gpu_has(self, key: OffloadKey) -> bool:
        """The key's block is cached on the GPU (any reference count)."""
        pool = self._gpu_block_pool
        if pool is None:
            return False
        group = int.from_bytes(bytes(key)[-4:], "big")
        return bool(pool.get_cached_block(BlockHash(bytes(key)[:-4]), [group]))

    def _storable_free_block(self, key: OffloadKey, config_idx_by_group: dict[int, int]):
        """(block, config_idx, num_tokens) for key if its GPU block is free (settled,
        the next eviction candidates, or held only by a pin) and chunk-aligned;
        else None."""
        group = int.from_bytes(bytes(key)[-4:], "big")
        config_idx = config_idx_by_group.get(group)
        if config_idx is None:
            return None
        found = self._gpu_block_pool.get_cached_block(BlockHash(bytes(key)[:-4]), [group])
        if not found:
            return None
        block = found[0]
        num_tokens = block.block_hash_num_tokens
        free = block.ref_cnt == 0 or (
            block.ref_cnt == 1 and block.block_id in self._wb_pinned_ids
        )
        tail_pos = self._tail_pos.get(key)
        if tail_pos is not None:
            return (block, config_idx, tail_pos) if free else None
        if block.block_hash is None or bytes(block.block_hash) != bytes(key):
            # A lookup-only alias (the answer tail's in-window blocks): an
            # offload key names a whole chunk, so the block it reaches is full.
            tpc = self.config.kv_group_configs[config_idx].tokens_per_chunk
            return (block, config_idx, tpc) if free else None
        if (not free or not num_tokens
                or num_tokens % self.config.kv_group_configs[config_idx].tokens_per_chunk):
            return None
        return block, config_idx, num_tokens

    def _note_in_pool(self, keys: Iterable[OffloadKey]) -> None:
        has = self._pool_has
        for key in keys:
            has[key] = None
            has.move_to_end(key)
        while len(has) > _POOL_HAS_MAX:
            has.popitem(last=False)

    def _pool_lacks(self, keys: list[OffloadKey]) -> list[OffloadKey]:
        """Of keys the band believes in the pool, those the pool does not hold
        (one lookup; its holds end with the step's session). Without a batch
        lookup every key is assumed gone, the old behaviour."""
        believed = [k for k in keys if k in self._pool_has]
        lookup = getattr(self.manager, "lookup_batch", None)
        if not believed or lookup is None:
            return believed
        results = lookup(believed, None)
        return [k for k, r in zip(believed, results) if r == LookupResult.MISS]

    def _forget_in_pool(self, keys: Iterable[OffloadKey]) -> int:
        """Keys the pool no longer holds: drop them (and, for a state key, its
        boundary's state set) from the band's view. Returns how many it knew."""
        n = 0
        for key in keys:
            if self._pool_has.pop(key, 0) is None:
                self._state_sets.pop(bytes(key)[:-4], None)
                n += 1
        return n

    def _prepare_store(self, keys: Any, req_context: Any) -> Any:
        out = self.manager.prepare_store(
            keys, req_context, trigger=StoreTrigger.ON_COMPUTE
        )
        self._note_evicted(out)
        return out

    def _prepare_store_run(
        self, keys: Any, tag: OffloadKey, whole: bool = False, held: bool = False
    ) -> Any:
        kw = {"held": True} if held else {}
        out = self.manager.prepare_store_run(keys, tag, whole=whole, **kw)
        self._note_evicted(out)
        return out

    def _note_evicted(self, store_output: Any) -> None:
        """A store's own evictions leave the pool: without this the band kept
        counting them as present, never rewrote them when the GPU dropped its
        copy, and counted that loss as evict_copied (H1, 2026-11-03)."""
        evicted = getattr(store_output, "evicted_keys", None) if store_output else None
        if evicted and WRITE_BACK:
            self._wb_counts["pool_evicted_forgot"] += self._forget_in_pool(evicted)

    def _on_gpu_evict(self, block: Any) -> None:
        """BlockPool hook: a hashed block is being reused. A member of a known
        run that the pool does not hold is lost (the band never waits for it);
        with WRITE_BACK_RESCUE set, up to that many per step are copied out
        instead, and the step's forward waits for the copy (bounded wait). A
        member the pool holds makes its run the pool's only copy: it is
        touched there (newest), so the pool evicts runs the GPU still holds
        first."""
        key = OffloadKey(bytes(block.block_hash))
        tag = self._key_run.get(key)
        if tag is None:
            self._wb_counts["evict_other"] += 1
            return
        if key in self._pool_has or key in self._wb_inflight:
            self._wb_counts["evict_copied"] += 1
            if key in self._pool_has:
                self._wb_left.setdefault(tag, key)
            return
        if len(self._wb_rescue) < WRITE_BACK_RESCUE:
            config_idx = self._config_idx_by_group.get(get_offload_group_idx(key))
            num_tokens = block.block_hash_num_tokens
            if config_idx is not None and num_tokens and not (
                num_tokens % self.config.kv_group_configs[config_idx].tokens_per_chunk
            ):
                self._wb_rescue.append((tag, key, block.block_id, config_idx))
                self._wb_counts["evict_rescued"] += 1
                return
        self._wb_counts["evict_uncopied"] += 1
    def _on_gpu_revive(self, block: Any) -> None:
        """BlockPool hook: a free hashed block is hit again on the GPU. If the
        band already copied it, that copy is (for now) a duplicate."""
        if self._wb_touching:
            return  # the band's own hold
        if self._wb_written.get(block.block_id, (None,))[0] == OffloadKey(
            bytes(block.block_hash)
        ):
            self._wb_counts["revived_copied"] += 1

    def _band_lead(self, now: float) -> int:
        """Free-queue positions the band scans: the blocks the GPU will reuse
        within LEAD_FACTOR copy latencies at the measured reuse rate."""
        pool = self._gpu_block_pool
        popped = getattr(pool, "num_popped", None)
        if popped is not None:
            dt = now - self._wb_rate_at
            if dt >= 0.5:
                rate = (popped - self._wb_popped) / dt
                self._wb_rate = 0.7 * self._wb_rate + 0.3 * rate
                self._wb_popped, self._wb_rate_at = popped, now
        latency = max(self._wb_latency, 0.05)
        lead = int(self._wb_rate * latency * WRITE_BACK_LEAD_FACTOR) + WRITE_BACK_SCAN
        return min(lead, WRITE_BACK_SCAN_MAX)

    def _build_write_back_jobs(self) -> dict[int, TransferJob]:
        """Write whole conversations that are about to leave the GPU, root first.

        A hashed block among the first ``_band_lead`` free-queue positions
        triggers its run: every free, chunk-aligned block of what a restore of
        that run reads is offered to the pool in one tagged, all-or-nothing
        store, copied as one job while held, and released to the queue head.
        The band holds at most WRITE_BACK_FREE_SHARE of the free blocks, so allocation is
        never starved by it; a block the GPU reuses before its copy started is
        counted as lost (see _on_gpu_evict), never waited for. Blocks of no
        known run are offered alone on classes without recurrent state."""
        pool = self._gpu_block_pool
        if not WRITE_BACK or pool is None or self.config.blocks_per_chunk != 1:
            return {}
        now = time.monotonic()
        rescue_jobs = self._build_rescue_jobs(now)
        held = sum(len(b) for b in self._wb_held.values())
        free = pool.get_num_free_blocks()
        budget = min(WRITE_BACK_MAX_HELD, int((free + held) * WRITE_BACK_FREE_SHARE)) - held
        lead = self._band_lead(now)
        self._wb_lead = lead
        if self._wb_left:
            self._pool_touch(list(self._wb_left.values()), None)
            self._wb_left.clear()
        self._note_pool_evictions()
        config_idx_by_group = self._config_idx_by_group
        units: list[tuple[OffloadKey | None, list]] = []
        seen_runs: set[OffloadKey] = set()
        # Pinned finished runs first, outside the budget: their blocks are out
        # of the free queue already. Pins end once the run's copy jobs hold
        # what they copy; a refused run stays pinned and is offered again the
        # next step, up to WRITE_BACK_PIN_HOLD_S. Unpinned after one refusal,
        # the GPU reused the run's newest blocks first and its tail was lost.
        pinned = []
        for tag, (pinned_at, _) in list(self._wb_pinned.items()):
            if tag not in self._run_keys:
                if now - pinned_at > WRITE_BACK_PIN_S:
                    self._unpin(tag)  # never recorded, or dropped
                continue
            if now - pinned_at > WRITE_BACK_PIN_HOLD_S:
                self._wb_counts["pin_expired"] += 1
                self._unpin(tag)
                continue
            pinned.append(tag)
            seen_runs.add(tag)
            members = self._run_members(tag, config_idx_by_group)
            if any(m[0] not in self._pool_has for m in members):
                units.append((tag, members))
        if budget <= 0 and self._wb_held:
            self._wb_counts["step_budget_full"] += 1
        queue = pool.free_block_queue
        node = queue.fake_free_list_head.next_free_block
        taken = 0
        for _ in range(lead):
            if node is None or node is queue.fake_free_list_tail or taken >= budget:
                break
            block, node = node, node.next_free_block
            if block.block_hash is None:
                continue
            key = OffloadKey(bytes(block.block_hash))
            written = self._wb_written.get(block.block_id)
            if (written is not None and written[0] == key and now - written[1] < 10.0
                    and key in self._pool_has):
                continue  # confirmed in the pool recently
            tag = self._key_run.get(key)
            if tag is not None:
                if tag in seen_runs:
                    continue
                seen_runs.add(tag)
                members = self._run_members(tag, config_idx_by_group)
                # Only members the pool lacks are held and copied. With none,
                # skip: a re-offer would make a run the GPU still holds newest
                # in the pool, ahead of runs only the pool holds.
                need = sum(1 for m in members if m[0] not in self._pool_has)
                if not need:
                    continue
                if taken + need > budget:
                    # A run larger than the whole budget is written alone
                    # once nothing else is held, rather than never.
                    if taken or self._wb_held:
                        self._wb_counts["run_deferred_budget"] += 1
                        continue
                    self._wb_counts["run_oversize"] += 1
                self._wb_counts["run_offered"] += 1
            else:
                if self._has_state_groups:
                    continue  # a lone block can never be restored
                found = self._storable_free_block(key, config_idx_by_group)
                if found is None:
                    continue
                members = [(key, *found)]
                need = 1
            units.append((tag, members))
            taken += need

        store_jobs = rescue_jobs
        refused: set[OffloadKey] = set()
        taking: list = []  # taken together, once every position is known
        for tag, members in units:
            keys = self._offer_keys(tag, members)
            if hasattr(self.manager, "prepare_store_run"):
                # A known run is a whole conversation; a block of no known
                # run is stored alone, as a run of its own.
                store_output = self._prepare_store_run(
                    keys, tag if tag is not None else keys[0], whole=tag is not None,
                    held=self._band_store_held(),
                )
            else:
                store_output = self._prepare_store(keys, None)
            if store_output is None and tag is not None:
                # The pool may have found the run unrestorable without keys
                # the band left out as present (another engine's store
                # evicted them before the feed said so): forget those the pool
                # no longer has and re-trim now, to what the GPU still holds
                # (waiting would lose the run: the GPU reuses its blocks). A
                # refusal for room forgets nothing; the run is offered again.
                offered = {m[0] for m in members}
                forgot = self._forget_in_pool(self._pool_lacks(
                    [k for k in self._run_keys.get(tag, ()) if k not in offered]
                ))
                if forgot and tag in self._run_keys:
                    self._wb_counts["store_refused_retrimmed"] += 1
                    retry = self._run_members(tag, config_idx_by_group)
                    if retry:
                        members = retry
                        keys = self._offer_keys(tag, members)
                        store_output = self._prepare_store_run(
                            keys, tag, whole=True, held=self._band_store_held()
                        )
            if store_output is None:
                self._wb_counts["store_refused"] += 1
                if tag is not None:
                    refused.add(tag)
                self._connector_stats.increase_counter(_ConnectorMetricName.ALLOCATION_FAILURE)
                continue
            self._drop_unwritten(store_output, members)
            chunk_by_key = dict(
                zip(store_output.keys_to_store, store_output.store_spec.block_ids.tolist())
            )
            new = []
            for key, block, config_idx, _num_tokens in members:
                self._wb_written[block.block_id] = (key, now)
                chunk = chunk_by_key.get(key)
                if chunk is None:
                    self._note_in_pool([key])  # already there (joined the run)
                    continue
                new.append((key, block, config_idx, chunk))
            if not new:
                continue
            taking += [m[1] for m in new]
            job_id, job = self._band_job(new, store_output, now)
            self._wb_held[job_id] = [m[1] for m in new]
            store_jobs[job_id] = job
        self._take_for_copy(taking)
        for tag in pinned:
            if tag in refused:
                self._wb_counts["pin_kept_refused"] += 1
            else:
                self._unpin(tag)  # its copy jobs hold what they copy
        return store_jobs

    def _offer_keys(self, tag: OffloadKey | None, members: list) -> list[OffloadKey]:
        """The keys a band store offers: the members it copies and, for a run,
        the chain keys the pool already holds, so they join the run. Left out,
        they stayed only in the conversation's older runs and left the pool
        with the oldest of them (2026-11-04)."""
        keys = [m[0] for m in members]
        if tag is None:
            return keys
        copying = set(keys)
        return [k for k in self._run_keys.get(tag, ()) if k in copying or k in self._pool_has]

    def _drop_unwritten(self, store_output: Any, members: list) -> None:
        """Release the rows a store allocated for keys no member writes: chain
        keys offered as present that the pool had evicted meanwhile (another
        engine's store, or the other model's in a joint arena). Left allocated
        they stayed pending until this engine left the pool, and a restore of
        the conversation could not read past them."""
        written = {m[0] for m in members}
        stale = [k for k in store_output.keys_to_store if k not in written]
        if stale:
            self._forget_in_pool(stale)
            self.manager.complete_store(
                stale, None, trigger=StoreTrigger.ON_COMPUTE, success=False
            )
            self._wb_counts["offered_evicted"] += len(stale)

    def _band_job(
        self, members: list[tuple[OffloadKey, Any, int, int]], store_output: Any, now: float
    ) -> tuple[int, TransferJob]:
        """One store job copying ``members`` (key, block, config_idx, chunk),
        ordered by group as GPULoadStoreSpec requires."""
        members = sorted(members, key=lambda m: m[2])
        num_groups = self._num_transfer_groups
        group_sizes = [0] * num_groups
        for m in members:
            group_sizes[m[2]] += 1
        keys = tuple(dict.fromkeys(m[0] for m in members))
        job_id = self._generate_job_id()
        self._job_statuses[job_id] = TransferJobStatus(
            req_id=_WRITE_BACK_REQ,
            pending_count=self.config.num_workers,
            keys=keys,
            is_store=True,
            trigger=_BAND_TRIGGER,
        )
        self._wb_inflight.update(keys)
        self._wb_submitted[job_id] = (now, len(members))
        self._wb_counts["blocks_submitted"] += len(members)
        self._wb_counts["tail_rows_copied"] += sum(m[0] in self._tail_pos for m in members)
        # blocks_per_chunk == 1: block_indices only offsets a partial first
        # chunk, which a whole-block copy never has.
        job = TransferJob(
            req_id=_WRITE_BACK_REQ,
            # Free, held blocks: no forward writes them, so the copy needs no
            # wait for the compute stream (its own lane in the worker).
            src_spec=GPULoadStoreSpec(
                [m[1].block_id for m in members],
                group_sizes=group_sizes,
                block_indices=[0] * num_groups,
                settled=True,
            ),
            dst_spec=type(store_output.store_spec)([m[3] for m in members]),
        )
        return job_id, job

    def _build_rescue_jobs(self, now: float) -> dict[int, TransferJob]:
        """WRITE_BACK_RESCUE: copy out run members the GPU reused this step
        before the band reached them. Their blocks now belong to a new request
        whose forward overwrites them, so each job is flushed: the worker waits
        for it before that forward (the bounded wait of the A/B)."""
        if not self._wb_rescue:
            return {}
        jobs: dict[int, TransferJob] = {}
        by_tag: dict[OffloadKey, list] = {}
        for tag, key, block_id, config_idx in self._wb_rescue:
            by_tag.setdefault(tag, []).append((key, block_id, config_idx))
        self._wb_rescue.clear()
        for tag, items in by_tag.items():
            store_output = self._prepare_store_run(
                [k for k, _, _ in items], tag, whole=False
            ) if hasattr(self.manager, "prepare_store_run") else None
            if store_output is None:
                self._wb_counts["rescue_refused"] += len(items)
                continue
            chunk_by_key = dict(
                zip(store_output.keys_to_store, store_output.store_spec.block_ids.tolist())
            )
            new = [
                (key, SimpleNamespace(block_id=block_id), config_idx, chunk_by_key[key])
                for key, block_id, config_idx in items
                if key in chunk_by_key
            ]
            if not new:
                continue
            job_id, job = self._band_job(new, store_output, now)
            self._wb_held[job_id] = []
            self._current_batch_jobs_to_flush.add(job_id)
            jobs[job_id] = job
        return jobs

    def _complete_write_back(
        self, job_id: int, keys: Iterable[OffloadKey], success: bool = True
    ) -> None:
        submitted = self._wb_submitted.pop(job_id, None)
        if submitted is not None and success:
            latency = time.monotonic() - submitted[0]
            self._wb_latency = 0.8 * self._wb_latency + 0.2 * latency
            self._wb_latency_max = max(self._wb_latency_max, latency)
            self._wb_counts["blocks_copied"] += submitted[1]
        elif submitted is not None:
            self._wb_counts["blocks_failed"] += submitted[1]
        self._wb_inflight.difference_update(keys)
        if success:
            self._note_in_pool(keys)
        self._release_write_back(job_id)

    def _note_pool_evictions(self) -> None:
        """Forget what the pool dropped since the last step (another engine's
        store, the other class's, or a held run evicted first). Without it the
        band skipped such runs as present, and the GPU then dropped the only
        copy, counted as copied."""
        evicted_fn = getattr(self.manager, "pool_evicted", None)
        if evicted_fn is None:
            return
        keys, overflow = evicted_fn()
        if overflow:
            self._wb_counts["pool_view_reset"] += 1
            self._pool_has.clear()
            self._state_sets.clear()
        elif keys:
            self._wb_counts["pool_evicted_seen"] += self._forget_in_pool(keys)

    def _take_for_copy(self, blocks: list) -> None:
        """Hold blocks for a copy, remembering where each sat in the free
        queue (see _release_write_back)."""
        for block in blocks:
            self._wb_prev[block.block_id] = block.prev_free_block if block.ref_cnt == 0 else None
        self._wb_touching = True
        try:
            self._gpu_block_pool.touch(blocks)
        finally:
            self._wb_touching = False

    def _release_write_back(self, job_id: int) -> None:
        """Return a copy job's blocks (still hashed) where they were: after
        their old free-queue predecessor, or at the head when it was reused
        meanwhile (that end of the queue is being consumed). A block that was
        not in the queue (a pin) goes to the tail, where freeing puts it. So
        copying to RAM never changes what VRAM evicts. Releasing every copied
        block to the head made VRAM drop sessions that fit in it (2026-11-05)."""
        queue = self._gpu_block_pool.free_block_queue
        head = queue.fake_free_list_head
        back = []
        for block in self._wb_held.pop(job_id, ()):
            block.ref_cnt -= 1
            prev = self._wb_prev.pop(block.block_id, None)
            if block.ref_cnt == 0:
                back.append((block, prev))
        waiting = {b.block_id for b, _ in back}
        while back:
            rest = []
            for block, prev in back:
                # A predecessor another copy still holds: look past it.
                for _ in range(len(self._wb_prev)):
                    if (prev is None or prev is head or prev.block_id in waiting
                            or prev.block_id not in self._wb_prev):
                        break
                    prev = self._wb_prev[prev.block_id]
                if prev is None:
                    queue.append(block)
                elif prev is head or (prev.ref_cnt == 0 and prev.next_free_block is not None):
                    nxt = prev.next_free_block
                    prev.next_free_block, block.prev_free_block = block, prev
                    block.next_free_block, nxt.prev_free_block = nxt, block
                    queue.num_free_blocks += 1
                elif prev.block_id in waiting:
                    rest.append((block, prev))  # after its predecessor is back
                    continue
                else:
                    queue.prepend_n([block])
                waiting.discard(block.block_id)
            if len(rest) == len(back):
                queue.prepend_n([b for b, _ in rest])
                break
            back = rest

    def _lookup_answer_tail(
        self,
        req_status: RequestOffloadState,
        complete_hit: int,
        max_num_new_tokens: int | None,
        readable_keys: set[OffloadKey],
    ) -> tuple[int | None, bool]:
        """Tokens a stored answer tail lets this request load, deepest first
        among the tails the core named, all of its rows or none; and whether
        the deepest reachable one is still being written (wait for it)."""
        req = req_status.req
        local = req_status.num_locally_computed_tokens
        reached = local + complete_hit
        ceiling = req.num_prompt_tokens - 1
        if max_num_new_tokens is not None:
            ceiling = min(ceiling, local + max_num_new_tokens)
        if req_status.max_load_tokens is not None:
            ceiling = min(ceiling, local + req_status.max_load_tokens)
        cands = [
            (resume, tail_hash)
            for resume, tail_hash in req.tail_candidates or ()
            if reached < resume <= ceiling
        ]
        if not cands:
            return None, False
        # One row per candidate in one call: most stop tokens end a message
        # that is not a stored turn, and they miss here.
        first_group = next(iter(self._config_idx_by_group))
        probes = lookup_results(
            self.manager,
            [make_offload_key(h, first_group) for _, h in cands],
            req_status.make_req_context(),
            False,
        )
        by_group = [gs.offload_keys for gs in req_status.group_states]
        waited = req_status.deferred_lookup_start_time
        may_wait = waited is None or time.monotonic() - waited < _TAIL_PENDING_WAIT_SEC
        for (resume, tail_hash), (_, probe) in zip(cands, list(probes)):
            if probe is LookupResult.MISS:
                continue
            keys = self._tail_span(by_group, local, resume, tail_hash)
            if keys is None:
                continue
            results = [
                r
                for _, r in lookup_results(
                    self.manager, keys, req_status.make_req_context(), True
                )
            ]
            if len(results) < len(keys) or LookupResult.MISS in results:
                continue
            if any(r is not LookupResult.HIT for r in results):
                # A row still being written or read back: wait for the deepest
                # tail, but never for longer than the bound, so a write that
                # never completes costs one recompute, not a stuck request.
                if may_wait:
                    return None, True
                continue
            req_status.partial_tail_boundary = resume
            req_status.tail_key = tail_hash
            readable_keys.update(keys)
            return resume - local, False
        return None, False

    def _maybe_set_prompt_boundary(
        self, req_status: RequestOffloadState, start: int
    ) -> None:
        """WRITE_BACK_PROMPT_BOUNDARY: make the last offload-chunk boundary
        strictly inside the prompt a junction, so the scheduler ends a chunk
        there and its recurrent state is handed off to the pool. Never moves a
        junction that is already set past the resume point."""
        if not (WRITE_BACK and WRITE_BACK_PROMPT_BOUNDARY and self._state_group_ids):
            return
        if self._chain_ref_group is None or self.config.retention_interval is None:
            return
        request = req_status.req
        tpc = self.config.kv_group_configs[self._chain_ref_group].tokens_per_chunk
        target = (request.num_prompt_tokens - 1) // tpc * tpc
        if target <= start or request.shared_prefix_boundary > start:
            return
        request.shared_prefix_boundary = target
        self._wb_counts["prompt_boundary_set"] += 1

    def _boundary_load_key(
        self, req_status: RequestOffloadState, group_idx: int, boundary: int
    ) -> OffloadKey:
        """The key the block at a partial boundary loads from: the answer
        tail's own row when the boundary is a tail, else the block hash there."""
        if req_status.tail_key is None:
            return req_status.register_boundary_key(group_idx, boundary)
        key = make_offload_key(req_status.tail_key, group_idx)
        req_status.key_index.positions[key] = boundary
        return key

    def request_flush_on_stop(self) -> None:
        """The engine is stopping (SIGTERM): from the next step, write every
        conversation cached on the GPU to the pool, then let the engine exit."""
        if self._flush_state is not None:
            return
        if (
            not WRITE_BACK
            or FLUSH_ON_STOP_SEC <= 0
            or self._gpu_block_pool is None
            or self.config.blocks_per_chunk != 1
            or not getattr(self.manager, "available", True)
        ):
            return
        self._flush_state = "armed"
        self._flush_t0 = time.monotonic()
        logger.info(
            "KV flush on stop: writing the GPU's cached conversations to the "
            "pool (budget %.0fs, %d runs known)",
            FLUSH_ON_STOP_SEC,
            len(self._run_keys),
        )

    def _build_flush_jobs(self) -> dict[int, TransferJob]:
        """Every known run with free GPU blocks the pool lacks, as one whole
        tagged store each (what a restore of it reads, see _restore_chain).

        These are the newest conversations, so they displace the pool's older
        runs like any band store. Runs still on the GPU are chosen newest
        first while their chains (chunks to write and chunks the pool holds)
        fit the rows the class can hold, including runs with nothing to write.
        Before anything is allocated, the chosen runs' chunks in the pool are
        touched: a load demotes the run it restores to the eviction head while
        the GPU holds it (the server promotes it again only when this engine
        leaves, after the flush), so without the touch the flush's own stores
        evicted conversations the GPU is about to drop, or one chosen run's
        store another's. The runs with chunks to write are stored oldest
        first, each offering its whole chain so the held chunks join it,
        which keeps the pool's recency order the GPU's, and copied newest
        first, so the newest are in the pool if the budget runs out (a store
        allocated but not copied by then is dropped with the engine)."""
        self._flush_state = "running"
        now = time.monotonic()
        config_idx_by_group = self._config_idx_by_group
        rows_fn = getattr(self.manager, "pool_flush_rows", None)
        capacity = rows_fn() if rows_fn is not None else None
        if not isinstance(capacity, int):
            capacity = None
        counts = self._flush_counts
        chosen: list[tuple[OffloadKey, list, list[OffloadKey]]] = []
        seen: set[OffloadKey] = set()
        rows = 0
        for tag in reversed(list(self._run_keys)):
            if tag not in self._run_keys:
                continue  # dropped by an earlier run's re-trim
            members = self._run_members(tag, config_idx_by_group)
            offer = self._offer_keys(tag, members)
            if not members and not any(self._gpu_has(k) for k in offer):
                counts["runs_nothing_to_write"] += 1
                continue  # off the GPU: its pool copy keeps its place
            new_rows = sum(1 for k in offer if k not in seen)
            if capacity is not None and rows + new_rows > capacity:
                counts["runs_pool_full"] += 1
                continue
            rows += new_rows
            seen.update(offer)
            chosen.append((tag, members, offer))
        copying = {m[0] for _, members, _ in chosen for m in members}
        held = [k for _, _, offer in chosen for k in offer if k not in copying]
        if held:
            self._pool_touch(held, None)  # newest run's first: it ends newest
        jobs: list[tuple[int, TransferJob]] = []
        taking: list = []
        for order, (tag, members, offer) in enumerate(reversed(chosen)):
            if not members:
                counts["runs_already_in_pool"] += 1
                continue  # touched above, nothing to write
            if hasattr(self.manager, "prepare_store_run"):
                store_output = self._prepare_store_run(offer, tag, whole=True)
            else:
                store_output = self._prepare_store([m[0] for m in members], None)
            if store_output is None:
                counts["runs_refused"] += 1
                continue
            self._drop_unwritten(store_output, members)
            chunk_by_key = dict(
                zip(store_output.keys_to_store, store_output.store_spec.block_ids.tolist())
            )
            new = []
            for key, block, config_idx, _num_tokens in members:
                chunk = chunk_by_key.get(key)
                if chunk is None:
                    self._note_in_pool([key])  # already there (joined the run)
                    continue
                new.append((key, block, config_idx, chunk))
            if not new:
                counts["runs_already_in_pool"] += 1
                continue
            taking += [m[1] for m in new]
            job_id, job = self._band_job(new, store_output, now)
            self._wb_held[job_id] = [m[1] for m in new]
            self._flush_jobs[job_id] = (order, len(new))
            counts["runs_submitted"] += 1
            counts["blocks_submitted"] += len(new)
            counts["tokens_submitted"] += max(m[3] for m in members)
            jobs.append((job_id, job))
        self._take_for_copy(taking)
        # Newest first: the worker submits store jobs in this order.
        jobs.reverse()
        logger.info(
            "KV flush on stop: %d runs (%d blocks) submitted in %.2fs; %d "
            "held chunks touched, class capacity %s rows, %d runs left out "
            "(over capacity), %d refused",
            counts["runs_submitted"],
            counts["blocks_submitted"],
            time.monotonic() - now,
            len(held),
            capacity,
            counts["runs_pool_full"],
            counts["runs_refused"],
        )
        return dict(jobs)

    def _flush_job_done(self, job_id: int) -> None:
        done = self._flush_jobs.pop(job_id, None)
        if done is not None:
            self._flush_counts["runs_written"] += 1
            self._flush_counts["blocks_written"] += done[1]

    def _flush_end(self, outcome: str) -> None:
        self._flush_state = outcome
        counts = self._flush_counts
        logger.info(
            "KV flush on stop %s after %.2fs: %d of %d runs written (%d of %d "
            "blocks, ~%d tokens submitted); %d runs left out (pool full), %d "
            "refused, %d with nothing to write",
            outcome,
            time.monotonic() - self._flush_t0,
            counts["runs_written"],
            counts["runs_submitted"],
            counts["blocks_written"],
            counts["blocks_submitted"],
            counts["tokens_submitted"],
            counts["runs_pool_full"],
            counts["runs_refused"],
            counts["runs_nothing_to_write"],
        )
