# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Asama Inc.

"""Target-aware asynchronous request scheduler.

Moves per-BMC contention waiting from worker threads into the asyncio event loop
so waiters for one slow BMC cannot starve unrelated healthy BMCs, while
preserving per-target serialization across caller cancellation.
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, TypeVar

T = TypeVar("T")


@dataclass
class _TargetGate:
    """FIFO asyncio lock and active/waiting reference count for one target."""

    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    refs: int = 0


class TargetRequestScheduler:
    """Serialize synchronous work per target asynchronously before thread dispatch.

    Waiting requests stay in the asyncio queue rather than holding worker
    threads blocked on ``RedfishProxy._bmc_io_lock``. Ownership of ``base_url``
    is acquired before submitting work to the executor and is released only when
    the executor future finishes, even if the awaiting caller task is cancelled.

    Note:
        Deleting a target entry when its reference count reaches zero bounds
        idle tracking state once requests finish; it does not cap pending
        queued requests during an unbounded flood.
    """

    def __init__(self, *, executor: Optional[Executor] = None) -> None:
        self._executor = executor
        self._targets: Dict[str, _TargetGate] = {}

    def tracked_targets_count(self) -> int:
        """Return number of targets with active or queued requests."""
        return len(self._targets)

    def _release_ref(
        self,
        base_url: str,
        gate: _TargetGate,
        *,
        unlock: bool,
    ) -> None:
        if unlock:
            gate.lock.release()
        gate.refs -= 1
        if gate.refs == 0 and not gate.lock.locked():
            if self._targets.get(base_url) is gate:
                del self._targets[base_url]

    async def run(
        self,
        base_url: str,
        fn: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Acquire target admission asynchronously, then execute ``fn`` in executor."""
        loop = asyncio.get_running_loop()
        gate = self._targets.get(base_url)
        if gate is None:
            gate = _TargetGate()
            self._targets[base_url] = gate

        # Increment synchronously before the first await so _release_ref cannot
        # evict this gate while we are waiting to acquire its lock.
        gate.refs += 1
        acquired = False
        try:
            await gate.lock.acquire()
            acquired = True
        except BaseException:
            self._release_ref(base_url, gate, unlock=acquired)
            raise

        ctx = contextvars.copy_context()
        call = functools.partial(ctx.run, fn, *args, **kwargs)
        try:
            exec_fut = loop.run_in_executor(self._executor, call)
        except BaseException:
            self._release_ref(base_url, gate, unlock=True)
            raise

        waiter: asyncio.Future[T] = loop.create_future()

        def _on_done(fut: asyncio.Future[T]) -> None:
            # Retrieve any executor exception unconditionally before releasing the
            # gate so cancelled or same-tick cancelling callers do not leak
            # "Future exception was never retrieved".
            exc: Optional[BaseException] = None if fut.cancelled() else fut.exception()
            self._release_ref(base_url, gate, unlock=True)

            if not waiter.done():
                if fut.cancelled():
                    waiter.cancel()
                elif exc is not None:
                    waiter.set_exception(exc)
                else:
                    waiter.set_result(fut.result())

        exec_fut.add_done_callback(_on_done)
        return await waiter
