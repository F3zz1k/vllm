# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The async worker that transfers experts in the background."""

import threading
import time
from collections import deque
from typing import TYPE_CHECKING

import torch
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import get_eplb_group
from vllm.logger import init_logger

from .eplb_utils import CpuGpuEvent, device_stream
from .migration_scheduler import schedule_migration_batches_for_layers
from .policy import PhasedEplbStats
from .policy_process import EplbPolicyProcess, EplbPolicyProcessError
from .rebalance_execute import AsyncEplbLayerResult, transfer_layer

if TYPE_CHECKING:
    from .eplb_state import EplbModelState, EplbState

logger = init_logger(__name__)


def _add_ms(cost: dict[str, float], key: str, started: float) -> None:
    """Add the milliseconds since `started` to `cost[key]` (move counters)."""
    cost[key] = cost.get(key, 0.0) + (time.perf_counter() - started) * 1e3


def start_async_worker(
    state: "EplbState",
    is_profile: bool = False,
) -> threading.Thread:
    rank = get_eplb_group().device_group.rank()
    device_index = state.device_index
    assert state.is_async

    policy_process = EplbPolicyProcess(state.policy) if not is_profile else None
    state.policy_process = policy_process

    def thread_target() -> None:
        try:
            assert device_index is not None
            torch.accelerator.set_device_index(device_index)
            stream = torch.Stream(device=torch.accelerator.current_accelerator())
            transfer_run_periodically(
                state=state,
                stream=stream,
                is_profile=is_profile,
            )
        except Exception as exc:
            state.async_worker_fatal_error = exc
            logger.exception("async loop error (Rank %d): %s", rank, str(exc))
        finally:
            if policy_process is not None:
                policy_process.close()

    thread = threading.Thread(target=thread_target, daemon=True)
    try:
        thread.start()
    except BaseException:
        if policy_process is not None:
            policy_process.close()
        state.policy_process = None
        raise
    return thread


def run_rebalance_experts(
    model_state: "EplbModelState",
    eplb_state: "EplbState",
    physical_to_logical_map_cpu: torch.Tensor,
    stream: torch.Stream,
) -> torch.Tensor:
    assert model_state.eplb_stats is not None
    eplb_stats = model_state.eplb_stats

    # Move the global expert load window to CPU for computation.
    with device_stream(stream):
        eplb_stats.global_expert_load_window = (
            eplb_stats.global_expert_load_window.cpu()
        )
        if isinstance(eplb_stats, PhasedEplbStats):
            eplb_stats.prefill_expert_load_window = (
                eplb_stats.prefill_expert_load_window.cpu()
            )
    global_expert_load_window = eplb_stats.global_expert_load_window
    if eplb_stats.tier_only:
        # A tier pass: every expert stays on its rank and in its slot; the
        # movers cut their tiers from the window.
        model_state.plan_load = global_expert_load_window
        return physical_to_logical_map_cpu.clone()
    # Compute new expert mappings for the model
    policy = eplb_state.policy_process or eplb_state.policy
    new_physical_to_logical_map = policy.rebalance_experts(
        eplb_stats,
        physical_to_logical_map_cpu,
    )
    new_physical_to_logical_map = eplb_state.order_tiers(
        model_state,
        new_physical_to_logical_map,
        global_expert_load_window,
        eplb_stats.num_gpus,
    )
    assert new_physical_to_logical_map.device == torch.device("cpu")
    # The movers of layers that place their own experts take the loads.
    model_state.plan_load = global_expert_load_window

    return new_physical_to_logical_map


def transfer_run_periodically(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool = False,
) -> None:
    rank = get_eplb_group().device_group.rank()
    while not state.async_worker_stop.is_set():
        if not state.rearrange_event.wait_for_record(timeout=0.1):
            continue
        # Preserve the signal's epoch even if waiting on the device fails.
        reset_epoch = state.rearrange_epoch
        eplb_cpu_group = state.rearrange_cpu_group
        try:
            state.rearrange_event.wait_on_device(stream)
            if state.async_worker_stop.is_set():
                return
            # rearrange() records the group only under fault tolerance.
            if eplb_cpu_group is None:
                eplb_cpu_group = get_eplb_group().cpu_group
            _transfer_cycle(state, stream, is_profile, reset_epoch, eplb_cpu_group)
        except Exception as exc:
            if state.async_worker_stop.is_set():
                return
            if isinstance(exc, EplbPolicyProcessError) or not (
                state.parallel_config.enable_fault_tolerance
            ):
                raise
            # Check the epoch after the store: an FT recovery at any point
            # since the cycle started then leaves no stale error in place.
            state.async_worker_recoverable_error = (exc, reset_epoch)
            if state.ft_reset_epoch != reset_epoch:
                state.async_worker_recoverable_error = None
            # FT keeps the thread alive so EPLB can resume after a retry.
            logger.exception(
                "async loop error (Rank %d); continuing under fault tolerance",
                rank,
            )


def _transfer_cycle(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool,
    reset_epoch: int,
    eplb_cpu_group: ProcessGroup,
) -> None:
    """Run one rebalance pass over all model states and layers."""
    eplb_group = get_eplb_group().device_group
    ep_rank = eplb_group.rank()

    assert state.is_async
    for model_state in state.model_states.values():
        layer_idx = 0
        # Set the async worker's CUDA stream on the communicator
        communicator = model_state.communicator
        assert communicator is not None
        communicator.set_stream(stream)
        num_layers = model_state.model.num_moe_layers

        t_start = time.perf_counter()
        physical_to_logical_map_cpu = None
        policy_error = None
        new_physical_to_logical_map = None
        if state.ft_reset_epoch == reset_epoch and not state.async_worker_stop.is_set():
            # Snapshot the physical_to_logical_map (synchronized with
            # rearrange_event) and copy it to CPU
            with device_stream(stream):
                physical_to_logical_map_cpu = model_state.physical_to_logical_map.cpu()
            try:
                new_physical_to_logical_map = run_rebalance_experts(
                    model_state, state, physical_to_logical_map_cpu, stream
                )
            except EplbPolicyProcessError as exc:
                policy_error = exc
        # Planning is timed on every path that reached it, the tier passes and
        # a failed policy process included: a cost counter that stops being
        # recorded is the regression here, not a slow plan.
        cost = model_state.move_cost
        cost["plan_ms"] = (time.perf_counter() - t_start) * 1e3

        migration_batches_by_layer = None
        if (
            policy_error is None
            and new_physical_to_logical_map is not None
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
            and state.parallel_config.eplb_config.migration_batching_enabled
        ):
            assert physical_to_logical_map_cpu is not None
            profile_name = "eplb: schedule migration batches"
            num_local_experts = model_state.model.expert_weights[0][0].shape[0]
            # The placement snapshots stay fixed for this rebalance cycle.
            # Precompute all layer schedules once, but execute transfers one
            # layer at a time below to preserve the migration lifecycle. This
            # profiling range therefore covers scheduling for every MoE layer.
            with torch.profiler.record_function(profile_name):
                migration_batches_by_layer = schedule_migration_batches_for_layers(
                    num_local_experts,
                    physical_to_logical_map_cpu.numpy(),
                    new_physical_to_logical_map.numpy(),
                )

        # Execute one EPLB layer transfer per model forward pass. Each iteration
        # of this loop will copy the new set of expert weights into
        # model_state.expert_buffer, which will be consumed by the main thread in
        # move_to_workspace.
        # We sync the rebalanced flag across ranks before each iteration so
        # all ranks make a coordinated decision to continue or stop.
        while layer_idx < num_layers:
            # Preserve the rearrangement epoch and group so stale work joins
            # cancellation on its old group only while that group is current.
            if (
                state.ft_reset_epoch != reset_epoch
                and eplb_cpu_group is not get_eplb_group().cpu_group
            ):
                return
            if state.ft_reset_epoch == reset_epoch:
                model_state.worker_progress = 2 * layer_idx
            stopping = state.async_worker_stop.is_set()
            flag = torch.tensor(
                [
                    int(
                        model_state.rebalanced
                        and state.ft_reset_epoch == reset_epoch
                        and not stopping
                        and policy_error is None
                    ),
                    int(policy_error is not None and not stopping),
                ],
                dtype=torch.int32,
                device="cpu",
            )
            started = time.perf_counter()
            torch.distributed.all_reduce(flag, group=eplb_cpu_group)
            _add_ms(cost, "flag_ms", started)
            if int(flag[1].item()):
                raise EplbPolicyProcessError(
                    "EPLB policy process failed on at least one rank"
                ) from policy_error
            if int(flag[0].item()) != eplb_cpu_group.size():
                log = (
                    logger.debug if state.async_worker_stop.is_set() else logger.warning
                )
                log(
                    "async worker (rank=%d): layer %d coordinated stop "
                    "(flag_sum=%d, group_size=%d)",
                    ep_rank,
                    layer_idx,
                    int(flag[0].item()),
                    eplb_cpu_group.size(),
                )
                if state.ft_reset_epoch == reset_epoch:
                    for cancelled_model in state.model_states.values():
                        cancelled_model.rebalanced = False
                return

            assert physical_to_logical_map_cpu is not None
            assert new_physical_to_logical_map is not None
            transfer_metadata = None
            prepared = None
            abandoned = False
            mover = (
                None if model_state.movers is None else model_state.movers[layer_idx]
            )
            if mover is not None:
                # The layer reads what it newly holds from the expert store
                # (this rank only); nothing crosses ranks.
                assert model_state.plan_load is not None
                started = time.perf_counter()
                try:
                    config = state.parallel_config.eplb_config
                    tier_only = bool(
                        model_state.eplb_stats is not None
                        and model_state.eplb_stats.tier_only
                    )
                    prepared = mover.prepare(
                        physical_to_logical_map_cpu[layer_idx].numpy(),
                        new_physical_to_logical_map[layer_idx].numpy(),
                        model_state.plan_load[layer_idx].float().numpy(),
                        config.tier_hysteresis,
                        **(
                            _tier_pass_args(state, model_state, layer_idx)
                            if tier_only
                            else {}
                        ),
                    )
                    if tier_only and config.tier_window_moves is not None:
                        _tier_reads(model_state, layer_idx).append(
                            (state.steps_total, int(prepared.stats.get("units", 0)))
                        )
                except Exception:
                    # A rearrangement is optional work: a read that failed or
                    # did not return must not take serving down. Nothing was
                    # mapped and the mover gave its rows back; the ranks agree
                    # (in the step hook) to leave this layer and the rest of
                    # the cycle as they are.
                    abandoned = True
                    logger.exception(
                        "EPLB layer %d (EP rank %d): the layer could not "
                        "prepare its move after %.1f s; abandoning the "
                        "rearrangement from this layer on",
                        layer_idx,
                        ep_rank,
                        time.perf_counter() - started,
                    )
                logger.debug(
                    "EPLB layer %d prepared in %.1f ms",
                    layer_idx,
                    (time.perf_counter() - started) * 1e3,
                )
                _add_ms(cost, "prepare_ms", started)
            else:
                started = time.perf_counter()
                transfer_metadata = transfer_layer(
                    old_layer_indices=physical_to_logical_map_cpu[layer_idx],
                    new_layer_indices=new_physical_to_logical_map[layer_idx],
                    expert_weights=model_state.model.expert_weights[layer_idx],
                    expert_weights_buffer=model_state.expert_buffer,
                    communicator=communicator,
                    ep_group=eplb_group,
                    is_profile=is_profile,
                    stream=stream,
                    layer_idx=layer_idx,
                    enable_migration_batching=(
                        state.parallel_config.eplb_config.migration_batching_enabled
                    ),
                    migration_batches=(
                        # This is only the current layer's schedule; it does not
                        # combine transfers from different layers.
                        migration_batches_by_layer[layer_idx]
                        if migration_batches_by_layer is not None
                        else None
                    ),
                )
                _add_ms(cost, "prepare_ms", started)

            # Wait until all writes to expert_buffer have finished before making the
            # AsyncEplbLayerResult visible to the main thread.
            started = time.perf_counter()
            if stream is not None:
                stream.synchronize()
            _add_ms(cost, "device_wait_ms", started)

            # Do not publish a stale transfer. The next layer's collective
            # coordinates cancellation with peers still finishing this layer.
            if state.async_worker_stop.is_set():
                if prepared is not None and mover is not None:
                    mover.discard(prepared)
                return
            if state.ft_reset_epoch == reset_epoch:
                # This event guarantees that expert_buffer will not be overwritten by
                # subsequent iterations of this loop until the main thread has consumed
                # it. Record is called by the main thread after move_from_buffer().
                consumed_event = CpuGpuEvent()
                model_state.pending_result = AsyncEplbLayerResult(
                    layer_idx=layer_idx,
                    new_physical_to_logical_map=new_physical_to_logical_map[layer_idx],
                    transfer_metadata=transfer_metadata,
                    consumed_event=consumed_event,
                    prepared=prepared,
                    abandoned=abandoned,
                )
                model_state.worker_progress = 2 * layer_idx + 1
                if state.ft_reset_epoch != reset_epoch:
                    model_state.pending_result = None
                else:
                    # Block this thread until the main thread and main stream
                    # finish copying expert_buffer into
                    # model_state.model.expert_weights[layer_idx]. The serving
                    # thread's commit is not the mover's time; the device wait
                    # after it is.
                    consumed_event.wait_host()
                    started = time.perf_counter()
                    consumed_event.wait(stream=stream)
                    # Host-issued writes (e.g. RDMA reads) are not stream-ordered.
                    if stream is not None:
                        stream.synchronize()
                    _add_ms(cost, "device_wait_ms", started)
                    assert model_state.pending_result is None
            elif prepared is not None and mover is not None:
                # A fault reset: the serving thread never consumes these rows.
                mover.discard(prepared)
            layer_idx += 1
        if (
            ep_rank == 0
            and state.ft_reset_epoch == reset_epoch
            and not state.async_worker_stop.is_set()
        ):
            tier_only = bool(
                model_state.eplb_stats is not None and model_state.eplb_stats.tier_only
            )
            logger.info(
                "Async EPLB %s %d/%d layers of %s in %.2f s.",
                "tier pass over" if tier_only else "rearranged",
                layer_idx,
                num_layers,
                model_state.model_name,
                time.perf_counter() - t_start,
            )
            _log_tier_classes(state, model_state)


def _tier_reads(model_state: "EplbModelState", layer_idx: int) -> deque:
    """The tier passes' reads of one layer on this rank: (EPLB step, units),
    oldest first (`EPLBConfig.tier_window_moves`)."""
    ledger = getattr(model_state, "tier_reads", None)
    if ledger is None:
        ledger = model_state.tier_reads = {}
    return ledger.setdefault(layer_idx, deque())


def _tier_pass_args(
    state: "EplbState", model_state: "EplbModelState", layer_idx: int
) -> dict:
    """A tier pass's arguments to a layer's mover: the read budget
    (`tier_max_moves`, less what the passes read in this layer over the last
    `window_size` steps when `tier_window_moves` caps it) and the gain test
    (`tier_min_gain`). Unset: the budget alone, as before."""
    config = state.parallel_config.eplb_config
    budget = config.tier_max_moves
    cap = config.tier_window_moves
    if cap is not None:
        reads = _tier_reads(model_state, layer_idx)
        since = state.steps_total - state.expert_load_window_size
        while reads and reads[0][0] <= since:
            reads.popleft()
        used = sum(n for _, n in reads)
        left = max(0, cap - used)
        if budget is None or left < budget:
            if used:
                state.tier_window_limited += 1
            budget = left
    args: dict = {"read_budget": budget}
    if config.tier_min_gain:
        args["min_gain"] = config.tier_min_gain
    return args


def _log_tier_classes(state: "EplbState", model_state: "EplbModelState") -> None:
    """One line after a pass over layers that keep their slots in tiers: per
    layer of this rank, the experts that are hot, warm and cold by the window
    the pass planned with, against the rows each tier has."""
    movers = model_state.movers
    if not movers or movers[0] is None or not hasattr(movers[0], "class_readout"):
        return
    config = state.parallel_config.eplb_config
    rows = [
        r
        for m in movers
        if m is not None
        for r in [
            m.class_readout(config.tier_hot, config.tier_warm, config.tier_hysteresis)
        ]
        if r is not None
    ]
    if not rows:
        return
    n = len(rows)

    def mean(key: str) -> float:
        return sum(r[key] for r in rows) / n

    logger.info(
        "EPLB tiers of %s: per layer hot %.1f, warm %.1f, cold %.1f (by the "
        "window: >= %g and >= %g x the mean expert) against card rows %d and "
        "pinned rows %d; warm or hot on the CPU %.1f, cold on the card %.1f; "
        "%d layers short of rows (%d rows in all).",
        model_state.model_name,
        mean("hot"),
        mean("warm"),
        mean("cold"),
        config.tier_hot,
        config.tier_warm,
        rows[0]["card_rows"],
        rows[0]["pinned_rows"],
        mean("warm_or_hot_on_cpu"),
        mean("cold_on_card"),
        sum(1 for r in rows if r["rows_short"] > 0),
        sum(r["rows_short"] for r in rows),
    )
