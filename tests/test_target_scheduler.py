# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Asama Inc.

"""Deterministic concurrency, cancellation, and lifecycle tests for TargetRequestScheduler."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import contextvars
import gc
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Coroutine, Iterable, TypeVar

import pytest

from redpool.scheduler import TargetRequestScheduler

T = TypeVar("T")
_CTX_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("_CTX_VAR", default="")
_HANG_TIMEOUT = 10.0


async def _flush_loop(turns: int = 2) -> None:
    """Advance ready callbacks on the running loop without sleeping."""
    loop = asyncio.get_running_loop()
    for _ in range(turns):
        marker: asyncio.Future[None] = loop.create_future()
        loop.call_soon(marker.set_result, None)
        await asyncio.wait_for(marker, timeout=_HANG_TIMEOUT)


def _wait_release(
    release: threading.Event,
    worker_errors: list[str],
    label: str,
) -> None:
    """Block a test worker up to _HANG_TIMEOUT; fail loudly rather than masking deadlocks."""
    if not release.wait(timeout=_HANG_TIMEOUT):
        msg = f"Timed out waiting to release {label}"
        worker_errors.append(msg)
        raise AssertionError(msg)


async def _cleanup_tasks(
    tasks: Iterable[asyncio.Task[Any]],
    *,
    cancel_pending: bool,
) -> None:
    """Bound cleanup of lingering test tasks without suppressing the primary failure."""
    pending = [t for t in tasks if not t.done()]
    if not pending:
        return
    if cancel_pending:
        for t in pending:
            t.cancel()
    with contextlib.suppress(BaseException):
        await asyncio.wait_for(
            asyncio.gather(*pending, return_exceptions=True),
            timeout=2.0,
        )


class _ControlledExecutor(concurrent.futures.Executor):
    """Executor queuing submitted callables for deterministic tick-level control."""

    def __init__(self) -> None:
        self.pending: list[
            tuple[concurrent.futures.Future[Any], Any, tuple[Any, ...], dict[str, Any]]
        ] = []

    def submit(
        self, fn: Callable[..., T], /, *args: Any, **kwargs: Any
    ) -> concurrent.futures.Future[T]:
        fut: concurrent.futures.Future[T] = concurrent.futures.Future()
        self.pending.append((fut, fn, args, kwargs))
        return fut

    def cancel_pending(self) -> None:
        for fut, _fn, _args, _kwargs in self.pending:
            if not fut.done():
                fut.cancel()


class _TrackingPool(ThreadPoolExecutor):
    """ThreadPoolExecutor counting worker submissions."""

    def __init__(self, max_workers: int) -> None:
        super().__init__(max_workers=max_workers)
        self._lock = threading.Lock()
        self.submissions = 0

    def submit(  # type: ignore[override]
        self, fn: Callable[..., T], /, *args: Any, **kwargs: Any
    ) -> concurrent.futures.Future[T]:
        with self._lock:
            self.submissions += 1
        return super().submit(fn, *args, **kwargs)


def _run_case(coro_fn: Callable[[], Coroutine[Any, Any, T]], *, eager: bool) -> T:
    async def runner() -> tuple[T, list[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        if eager:
            loop.set_task_factory(asyncio.eager_task_factory)
        unhandled: list[dict[str, Any]] = []
        loop.set_exception_handler(lambda _loop, ctx: unhandled.append(ctx))
        return await coro_fn(), unhandled

    result, unhandled = asyncio.run(runner())
    gc.collect()
    assert unhandled == [], f"Unhandled event-loop exceptions: {unhandled}"
    return result


@pytest.mark.parametrize("eager", [False, True])
def test_per_target_serialization(eager: bool) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with _TrackingPool(max_workers=4) as pool:
            sched = TargetRequestScheduler(executor=pool)
            entered = [asyncio.Event() for _ in range(4)]
            releases = [threading.Event() for _ in range(4)]
            active, max_active, order = 0, 0, []
            worker_errors: list[str] = []
            guard = threading.Lock()

            def op(idx: int) -> int:
                nonlocal active, max_active
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                    order.append(idx)
                loop.call_soon_threadsafe(entered[idx].set)
                _wait_release(releases[idx], worker_errors, f"op-{idx}")
                with guard:
                    active -= 1
                return idx

            tasks = [
                asyncio.create_task(sched.run("https://bmc-a", op, i)) for i in range(4)
            ]
            completed = False
            try:
                for idx in range(4):
                    await asyncio.wait_for(entered[idx].wait(), timeout=_HANG_TIMEOUT)
                    await _flush_loop()
                    assert pool.submissions == idx + 1
                    assert active == 1
                    assert not any(entered[j].is_set() for j in range(idx + 1, 4))
                    releases[idx].set()

                assert await asyncio.wait_for(
                    asyncio.gather(*tasks), timeout=_HANG_TIMEOUT
                ) == [0, 1, 2, 3]
                assert not worker_errors, worker_errors
                assert order == [0, 1, 2, 3]
                assert max_active == 1
                assert sched.tracked_targets_count() == 0
                completed = True
            finally:
                for rel in releases:
                    rel.set()
                await _cleanup_tasks(tasks, cancel_pending=not completed)

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
def test_cross_target_progress_under_constrained_executor(eager: bool) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with _TrackingPool(max_workers=2) as pool:
            sched = TargetRequestScheduler(executor=pool)
            a0_entered = asyncio.Event()
            release_a0 = threading.Event()
            worker_errors: list[str] = []

            def op_a(idx: int) -> str:
                if idx == 0:
                    loop.call_soon_threadsafe(a0_entered.set)
                    _wait_release(release_a0, worker_errors, "op_a-0")
                return f"a-{idx}"

            t_a0 = asyncio.create_task(sched.run("https://bmc-a", op_a, 0))
            waiters: list[asyncio.Task[str]] = []
            completed = False
            try:
                await asyncio.wait_for(a0_entered.wait(), timeout=_HANG_TIMEOUT)
                waiters = [
                    asyncio.create_task(sched.run("https://bmc-a", op_a, i))
                    for i in range(1, 7)
                ]
                await _flush_loop()
                assert pool.submissions == 1
                assert sched.tracked_targets_count() == 1

                b_result = await asyncio.wait_for(
                    sched.run("https://bmc-b", lambda: "b-ok"),
                    timeout=_HANG_TIMEOUT,
                )
                assert b_result == "b-ok"
                assert not release_a0.is_set()
                assert pool.submissions == 2

                release_a0.set()
                assert await asyncio.wait_for(
                    asyncio.gather(t_a0, *waiters), timeout=_HANG_TIMEOUT
                ) == [f"a-{i}" for i in range(7)]
                assert not worker_errors, worker_errors
                assert pool.submissions == 8
                assert sched.tracked_targets_count() == 0
                completed = True
            finally:
                release_a0.set()
                await _cleanup_tasks([t_a0, *waiters], cancel_pending=not completed)

    _run_case(main, eager=eager)


def test_structural_starvation_regression_vs_direct_executor() -> None:
    """Direct per-request submission fills all workers; TargetRequestScheduler does not."""

    async def probe(*, use_scheduler: bool) -> tuple[int, bool]:
        loop = asyncio.get_running_loop()
        with _TrackingPool(max_workers=2) as pool:
            rlock = threading.RLock()
            sched = TargetRequestScheduler(executor=pool)
            a0_entered = asyncio.Event()
            release_a0 = threading.Event()
            worker_errors: list[str] = []
            isolated = False

            def slow_bmc(idx: int) -> str:
                with rlock:
                    if idx == 0:
                        loop.call_soon_threadsafe(a0_entered.set)
                        _wait_release(release_a0, worker_errors, "slow_bmc-0")
                    return f"a-{idx}"

            async def dispatch(target: str, fn: Callable[[], str]) -> str:
                return await (
                    sched.run(target, fn)
                    if use_scheduler
                    else loop.run_in_executor(pool, fn)
                )

            t_a0 = asyncio.create_task(dispatch("https://bmc-a", lambda: slow_bmc(0)))
            waiters: list[asyncio.Task[str]] = []
            completed = False
            try:
                await asyncio.wait_for(a0_entered.wait(), timeout=_HANG_TIMEOUT)
                waiters = [
                    asyncio.create_task(
                        dispatch("https://bmc-a", lambda i=i: slow_bmc(i))
                    )
                    for i in range(1, 5)
                ]
                await _flush_loop()
                subs = pool.submissions
                if use_scheduler:
                    b_res = await asyncio.wait_for(
                        dispatch("https://bmc-b", lambda: "b-ok"),
                        timeout=_HANG_TIMEOUT,
                    )
                    assert b_res == "b-ok"
                    isolated = not release_a0.is_set()

                release_a0.set()
                await asyncio.wait_for(
                    asyncio.gather(t_a0, *waiters), timeout=_HANG_TIMEOUT
                )
                assert not worker_errors, worker_errors
                completed = True
                return subs, isolated
            finally:
                release_a0.set()
                await _cleanup_tasks([t_a0, *waiters], cancel_pending=not completed)

    assert asyncio.run(probe(use_scheduler=False)) == (5, False)
    assert asyncio.run(probe(use_scheduler=True)) == (1, True)


@pytest.mark.parametrize("eager", [False, True])
def test_multi_target_concurrency(eager: bool) -> None:
    async def main() -> None:
        with ThreadPoolExecutor(max_workers=4) as executor:
            sched = TargetRequestScheduler(executor=executor)
            barrier = threading.Barrier(4, timeout=_HANG_TIMEOUT)
            tasks = [
                asyncio.create_task(
                    sched.run(
                        f"https://bmc-{i}",
                        lambda n=str(i): (barrier.wait(timeout=_HANG_TIMEOUT), n)[1],
                    )
                )
                for i in range(1, 5)
            ]
            completed = False
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*tasks), timeout=_HANG_TIMEOUT
                )
                assert results == ["1", "2", "3", "4"]
                assert sched.tracked_targets_count() == 0
                completed = True
            finally:
                if not completed:
                    barrier.abort()
                await _cleanup_tasks(tasks, cancel_pending=not completed)

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
def test_queued_cancellation_never_dispatches_and_cleans_up(eager: bool) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with _TrackingPool(max_workers=2) as pool:
            sched = TargetRequestScheduler(executor=pool)
            entered = asyncio.Event()
            release = threading.Event()
            worker_errors: list[str] = []
            executed: list[str] = []

            def op(tag: str) -> str:
                executed.append(tag)
                if tag == "first":
                    loop.call_soon_threadsafe(entered.set)
                    _wait_release(release, worker_errors, "queued-cancel-first")
                return tag

            t1 = asyncio.create_task(sched.run("https://bmc-a", op, "first"))
            t2: asyncio.Task[str] | None = None
            t3: asyncio.Task[str] | None = None
            completed = False
            try:
                await asyncio.wait_for(entered.wait(), timeout=_HANG_TIMEOUT)
                t2 = asyncio.create_task(sched.run("https://bmc-a", op, "cancelled"))
                t3 = asyncio.create_task(sched.run("https://bmc-a", op, "third"))
                await _flush_loop()
                assert pool.submissions == 1
                t2.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(t2, timeout=_HANG_TIMEOUT)

                release.set()
                assert await asyncio.wait_for(t1, timeout=_HANG_TIMEOUT) == "first"
                assert await asyncio.wait_for(t3, timeout=_HANG_TIMEOUT) == "third"
                assert not worker_errors, worker_errors
                assert executed == ["first", "third"]
                assert pool.submissions == 2
                assert sched.tracked_targets_count() == 0
                completed = True
            finally:
                release.set()
                await _cleanup_tasks(
                    [t for t in (t1, t2, t3) if t is not None],
                    cancel_pending=not completed,
                )

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
def test_running_cancellation_and_repeated_cancel_preserve_ownership(
    eager: bool,
) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with _TrackingPool(max_workers=2) as pool:
            sched = TargetRequestScheduler(executor=pool)
            t1_started, t2_entered = asyncio.Event(), asyncio.Event()
            release_t1, t1_finished = threading.Event(), threading.Event()
            worker_errors: list[str] = []
            overlap = False

            def slow_op() -> str:
                loop.call_soon_threadsafe(t1_started.set)
                _wait_release(release_t1, worker_errors, "running-cancel-slow_op")
                t1_finished.set()
                return "done"

            def second_op() -> bool:
                nonlocal overlap
                loop.call_soon_threadsafe(t2_entered.set)
                overlap = overlap or not t1_finished.is_set()
                return t1_finished.is_set()

            t1 = asyncio.create_task(sched.run("https://bmc-a", slow_op))
            t2: asyncio.Task[bool] | None = None
            completed = False
            try:
                await asyncio.wait_for(t1_started.wait(), timeout=_HANG_TIMEOUT)
                t1.cancel()
                t1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(t1, timeout=_HANG_TIMEOUT)

                t2 = asyncio.create_task(sched.run("https://bmc-a", second_op))
                await _flush_loop()
                assert not t2.done() and not t2_entered.is_set()
                assert pool.submissions == 1
                assert sched.tracked_targets_count() == 1

                release_t1.set()
                assert await asyncio.wait_for(t2, timeout=_HANG_TIMEOUT) is True
                assert not worker_errors, worker_errors
                assert not overlap
                assert pool.submissions == 2
                assert sched.tracked_targets_count() == 0
                completed = True
            finally:
                release_t1.set()
                await _cleanup_tasks(
                    [t for t in (t1, t2) if t is not None],
                    cancel_pending=not completed,
                )

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
def test_backend_exception_and_cancelled_caller_exception(eager: bool) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=2) as executor:
            sched = TargetRequestScheduler(executor=executor)
            entered = asyncio.Event()
            release = threading.Event()
            worker_errors: list[str] = []

            def failing_sync() -> None:
                raise RuntimeError("boom-sync")

            with pytest.raises(RuntimeError, match="boom-sync"):
                await asyncio.wait_for(
                    sched.run("https://bmc-a", failing_sync),
                    timeout=_HANG_TIMEOUT,
                )
            assert sched.tracked_targets_count() == 0

            def failing_after_cancel() -> None:
                loop.call_soon_threadsafe(entered.set)
                _wait_release(release, worker_errors, "failing_after_cancel")
                raise ValueError("boom-after-cancel")

            task = asyncio.create_task(sched.run("https://bmc-a", failing_after_cancel))
            completed = False
            try:
                await asyncio.wait_for(entered.wait(), timeout=_HANG_TIMEOUT)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=_HANG_TIMEOUT)

                release.set()
                recovered = await asyncio.wait_for(
                    sched.run("https://bmc-a", lambda: "recovered"),
                    timeout=_HANG_TIMEOUT,
                )
                assert recovered == "recovered"
                assert not worker_errors, worker_errors
                assert sched.tracked_targets_count() == 0
                completed = True
            finally:
                release.set()
                await _cleanup_tasks([task], cancel_pending=not completed)

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
@pytest.mark.parametrize("cancel_first", [True, False])
@pytest.mark.parametrize("outcome", ["exception", "result"])
def test_same_tick_cancel_and_completion_races_no_unhandled_future(
    eager: bool,
    cancel_first: bool,
    outcome: str,
) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        executor = _ControlledExecutor()
        sched = TargetRequestScheduler(executor=executor)
        task = asyncio.create_task(sched.run("https://bmc-a", lambda: None))
        completed = False
        try:
            if not eager:
                await _flush_loop(1)
            cf_fut = executor.pending[0][0]

            def complete() -> None:
                if outcome == "exception":
                    cf_fut.set_exception(RuntimeError("same-tick-boom"))
                else:
                    cf_fut.set_result("ok")

            def race() -> None:
                if cancel_first:
                    task.cancel()
                    complete()
                else:
                    complete()
                    task.cancel()

            loop.call_soon(race)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=_HANG_TIMEOUT)
            await _flush_loop()
            assert sched.tracked_targets_count() == 0
            completed = True
        finally:
            if not completed:
                executor.cancel_pending()
            await _cleanup_tasks([task], cancel_pending=not completed)

    _run_case(main, eager=eager)


def test_executor_future_cancellation_and_submit_failure_release_gate() -> None:
    async def check_future_cancel() -> None:
        executor = _ControlledExecutor()
        sched = TargetRequestScheduler(executor=executor)
        task = asyncio.create_task(sched.run("https://bmc-a", lambda: "ok"))
        next_task: asyncio.Task[str] | None = None
        completed = False
        try:
            await _flush_loop(1)
            assert executor.pending[0][0].cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=_HANG_TIMEOUT)
            await _flush_loop()
            assert sched.tracked_targets_count() == 0

            next_task = asyncio.create_task(sched.run("https://bmc-a", lambda: "next"))
            await _flush_loop(1)
            executor.pending[1][0].set_result("next")
            assert await asyncio.wait_for(next_task, timeout=_HANG_TIMEOUT) == "next"
            assert sched.tracked_targets_count() == 0
            completed = True
        finally:
            if not completed:
                executor.cancel_pending()
            await _cleanup_tasks(
                [t for t in (task, next_task) if t is not None],
                cancel_pending=not completed,
            )

    class _FailingExecutor(concurrent.futures.Executor):
        def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("executor-down")

    async def check_submit_failure() -> None:
        sched = TargetRequestScheduler(executor=_FailingExecutor())
        with pytest.raises(RuntimeError, match="executor-down"):
            await asyncio.wait_for(
                sched.run("https://bmc-a", lambda: 1), timeout=_HANG_TIMEOUT
            )
        assert sched.tracked_targets_count() == 0

    asyncio.run(check_future_cancel())
    asyncio.run(check_submit_failure())


def test_loop_shutdown_and_idle_cleanup() -> None:
    sched = TargetRequestScheduler()
    entered = asyncio.Event()
    release, finished = threading.Event(), threading.Event()
    shutdown_errors: list[str] = []

    async def shutdown_main() -> None:
        loop = asyncio.get_running_loop()

        def slow() -> str:
            loop.call_soon_threadsafe(entered.set)
            _wait_release(release, shutdown_errors, "shutdown-slow")
            finished.set()
            return "ok"

        task = asyncio.create_task(sched.run("https://bmc-a", slow))
        completed = False
        try:
            await asyncio.wait_for(entered.wait(), timeout=_HANG_TIMEOUT)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=_HANG_TIMEOUT)
            completed = True
        finally:
            release.set()
            await _cleanup_tasks([task], cancel_pending=not completed)

    asyncio.run(shutdown_main())
    assert not shutdown_errors, shutdown_errors
    assert finished.is_set() and sched.tracked_targets_count() == 0

    async def many_targets_main() -> None:
        with ThreadPoolExecutor(max_workers=4) as executor:
            many = TargetRequestScheduler(executor=executor)
            await asyncio.wait_for(
                asyncio.gather(
                    *[many.run(f"https://bmc-{i}", lambda x=i: x) for i in range(500)]
                ),
                timeout=_HANG_TIMEOUT,
            )
            assert many.tracked_targets_count() == 0

            loop = asyncio.get_running_loop()
            e, rel = asyncio.Event(), threading.Event()
            worker_errors: list[str] = []

            def hold_target() -> str:
                loop.call_soon_threadsafe(e.set)
                _wait_release(rel, worker_errors, "hold_target")
                return "done"

            t_hold = asyncio.create_task(many.run("https://bmc-ref", hold_target))
            t_wait: asyncio.Task[str] | None = None
            completed = False
            try:
                await asyncio.wait_for(e.wait(), timeout=_HANG_TIMEOUT)
                t_wait = asyncio.create_task(
                    many.run("https://bmc-ref", lambda: "never")
                )
                await _flush_loop()
                t_wait.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(t_wait, timeout=_HANG_TIMEOUT)
                assert many.tracked_targets_count() == 1

                rel.set()
                assert await asyncio.wait_for(t_hold, timeout=_HANG_TIMEOUT) == "done"
                assert not worker_errors, worker_errors
                assert many.tracked_targets_count() == 0
                completed = True
            finally:
                rel.set()
                await _cleanup_tasks(
                    [t for t in (t_hold, t_wait) if t is not None],
                    cancel_pending=not completed,
                )

    _run_case(many_targets_main, eager=False)


@pytest.mark.parametrize("eager", [False, True])
def test_contextvars_and_simultaneous_release_waiter_cancellation(eager: bool) -> None:
    async def main() -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sched = TargetRequestScheduler(executor=pool)
            _CTX_VAR.set("bmc-10.0.0.1")
            seen = await asyncio.wait_for(
                sched.run("https://10.0.0.1", _CTX_VAR.get),
                timeout=_HANG_TIMEOUT,
            )
            assert seen == "bmc-10.0.0.1"

        executor = _ControlledExecutor()
        ctrl = TargetRequestScheduler(executor=executor)
        t1 = asyncio.create_task(ctrl.run("https://bmc-a", lambda: "t1"))
        t2: asyncio.Task[str] | None = None
        t3: asyncio.Task[str] | None = None
        completed = False
        try:
            if not eager:
                await _flush_loop(1)
            t2 = asyncio.create_task(ctrl.run("https://bmc-a", lambda: "t2"))
            t3 = asyncio.create_task(ctrl.run("https://bmc-a", lambda: "t3"))
            await _flush_loop()
            assert len(executor.pending) == 1

            executor.pending[0][0].set_result("t1")
            t2.cancel()
            assert await asyncio.wait_for(t1, timeout=_HANG_TIMEOUT) == "t1"
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(t2, timeout=_HANG_TIMEOUT)
            await _flush_loop()
            assert len(executor.pending) == 2
            executor.pending[1][0].set_result("t3")
            assert await asyncio.wait_for(t3, timeout=_HANG_TIMEOUT) == "t3"
            assert ctrl.tracked_targets_count() == 0
            completed = True
        finally:
            if not completed:
                executor.cancel_pending()
            await _cleanup_tasks(
                [t for t in (t1, t2, t3) if t is not None],
                cancel_pending=not completed,
            )

    _run_case(main, eager=eager)
