# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch copy mechanism that submits each transfer from a copy thread.

On XPU the batch copy op waits per descriptor (device to host) or does a CPU
staging memcpy (host to device) inside the call, so on the caller (the
engine's forward thread) it blocks the forward for the whole copy. Here the
caller only queues the transfer; one FIFO thread per engine runs it.

The waits a transfer needs are made on the host, on that thread, never
enqueued on the device: the copy engine runs the commands of every stream in
one order, so a copy queued behind a device-side wait for compute holds back
every other stream's copies until that compute ends (measured: an independent
D2H finished with the matmul it did not depend on).

Selected by the XPU runtime with VLLM_KV_OFFLOAD_COPY_THREAD=1. The staged
copies (staged_copy.py) run their own closures through `ThreadedCopyStream.run`.
"""

import os
import queue
import threading
from collections.abc import Callable

import torch

from vllm.logger import init_logger
from vllm.v1.kv_offload.cpu.engines.base import CopyBatch, CopyStream
from vllm.v1.kv_offload.cpu.engines.torch import TorchCopyEngine, TorchEngineConfig

logger = init_logger(__name__)

COPY_THREAD = os.environ.get("VLLM_KV_OFFLOAD_COPY_THREAD", "0") == "1"


class _CopyThread:
    """One FIFO thread running submitted jobs in order. A job reports its own
    transfer failures; an exception escaping one stops the thread from running
    any later job (`error` is then set, and every later job counts as run)."""

    def __init__(self, name: str, device_index: int | None) -> None:
        self._q: queue.SimpleQueue = queue.SimpleQueue()
        self._device_index = device_index
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, fn: Callable[[], None]) -> threading.Event:
        done = threading.Event()
        self._q.put((fn, done))
        return done

    def _run(self) -> None:
        if self._device_index is not None:
            torch.accelerator.set_device_index(self._device_index)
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


class ThreadedCopyStream(CopyStream):
    """A torch stream and the events of one transfer, run on the engine's
    copy thread. Waits recorded before `submit`/`run` are made there."""

    def __init__(self, engine: "ThreadedCopyEngine"):
        self._engine = engine
        config = engine.config
        self.stream = config.device_module.Stream()
        self._start = torch.Event(enable_timing=config.enable_timing)
        self._end = torch.Event(enable_timing=config.enable_timing)
        self._compute: torch.Event | None = None
        self._previous: ThreadedCopyStream | None = None
        self._submitted: threading.Event | None = None
        self._error: RuntimeError | None = None

    def wait_for_compute(self) -> None:
        self._compute = torch.Event()
        self._compute.record(torch.accelerator.current_stream())

    def make_compute_wait(self) -> None:
        self._wait_submitted()
        torch.accelerator.current_stream().wait_event(self._end)

    def wait_for(self, previous: CopyStream) -> None:
        assert isinstance(previous, ThreadedCopyStream)
        # The thread runs jobs in order, so the previous job has recorded its
        # end event when this one waits for it; a pooled stream is re-recorded
        # only by a later job.
        self._previous = previous

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        config = self._engine.config
        device_to_cpu = self._engine.device_to_cpu

        def copy(stream) -> None:
            if num_ops:
                src, dst, sizes = batch.payload
                # See TorchCopyStream.submit for the source access order.
                config.copy_fn(
                    src[:num_ops],
                    dst[:num_ops],
                    sizes[:num_ops],
                    is_src_access_order_any=not device_to_cpu,
                )

        self.run(copy)

    def run(self, copy: Callable[[torch.Stream], None]) -> None:
        """Queue `copy(stream)` on the copy thread, after the waits recorded
        since the last run, between this transfer's start and end events. A
        RuntimeError it raises fails the transfer; any other stops the thread
        (fatal, see `CopyStream`)."""
        compute, previous = self._compute, self._previous
        self._compute = self._previous = None
        self._error = None
        engine = self._engine

        def job() -> None:
            try:
                if compute is not None:
                    compute.synchronize()
                if previous is not None:
                    previous._end.synchronize()
                with engine.config.device_module.stream(self.stream):
                    self._start.record(self.stream)
                    copy(self.stream)
                    self._end.record(self.stream)
            except RuntimeError as e:
                logger.exception(
                    "KV offload %s copy failed",
                    "device->CPU" if engine.device_to_cpu else "CPU->device",
                )
                self._error = e
                self.abort()

        self._submitted = engine.thread().submit(job)

    def abort(self) -> None:
        if self._engine.config.clear_error is not None:
            self._engine.config.clear_error()
        self._end.record(self.stream)

    def _wait_submitted(self) -> None:
        if self._submitted is not None:
            self._submitted.wait()
        self._check()

    def _check(self) -> None:
        thread_error = self._engine.thread_error()
        if thread_error is not None:
            raise thread_error
        if self._error is not None:
            raise self._error

    def done(self) -> bool:
        if self._submitted is not None and not self._submitted.is_set():
            return False
        self._check()
        return self._end.query()

    def synchronize(self) -> None:
        self._wait_submitted()
        self._end.synchronize()

    def elapsed_seconds(self) -> float | None:
        self._check()
        if not self._engine.config.enable_timing:
            return None
        # elapsed_time is in milliseconds.
        return self._start.elapsed_time(self._end) * 1e-3


class ThreadedCopyEngine(TorchCopyEngine):
    """`TorchCopyEngine` whose transfers run on one copy thread."""

    def __init__(self, config: TorchEngineConfig, *, device_to_cpu: bool):
        super().__init__(config, device_to_cpu=device_to_cpu)
        self._device_index = torch.accelerator.current_device_index()
        self._thread: _CopyThread | None = None

    def new_stream(self) -> ThreadedCopyStream:
        return ThreadedCopyStream(self)

    def thread(self) -> _CopyThread:
        """The copy thread, started on first use."""
        if self._thread is None:
            kind = "d2h" if self.device_to_cpu else "h2d"
            self._thread = _CopyThread(f"kv-copy-{kind}", self._device_index)
        return self._thread

    def thread_error(self) -> BaseException | None:
        return None if self._thread is None else self._thread.error

    def close(self) -> None:
        if self._thread is not None:
            self._thread.stop()
            self._thread = None
