# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Asama Inc.

"""Deterministic concurrency, cancellation, and lifecycle tests for TargetRequestScheduler."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import gc
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Coroutine, TypeVar

import pytest

from redpool.scheduler import TargetRequestScheduler

T = TypeVar("T")
_CTX_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("_CTX_VAR", default="")


async def _flush_loop(turns: int = 2) -> None:
    """Advance ready callbacks on the running loop without sleeping."""
    loop = asyncio.get_running_loop()
    for _ in range(turns):
        marker: asyncio.Future[None] = loop.create_future()
        loop.call_soon(marker.set_result, None)
        await marker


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
            guard = threading.Lock()

            def op(idx: int) -> int:
                nonlocal active, max_active
                with guard:
                    active += 1
                    max_active = max(max_active, active)
                    order.append(idx)
                loop.call_soon_threadsafe(entered[idx].set)
                releases[idx].wait()
                with guard:
                    active -= 1
                return idx

            tasks = [
                asyncio.create_task(sched.run("https://bmc-a", op, i)) for i in range(4)
            ]
            try:
                for idx in range(4):
                    await entered[idx].wait()
                    await _flush_loop()
                    assert pool.submissions == idx + 1
                    assert active == 1
                    assert not any(entered[j].is_set() for j in range(idx + 1, 4))
                    releases[idx].set()
            finally:
                for rel in releases:
                    rel.set()

            assert await asyncio.gather(*tasks) == [0, 1, 2, 3]
            assert order == [0, 1, 2, 3]
            assert max_active == 1
            assert sched.tracked_targets_count() == 0

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
def test_cross_target_progress_under_constrained_executor(eager: bool) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with _TrackingPool(max_workers=2) as pool:
            sched = TargetRequestScheduler(executor=pool)
            a0_entered = asyncio.Event()
            release_a0 = threading.Event()

            def op_a(idx: int) -> str:
                if idx == 0:
                    loop.call_soon_threadsafe(a0_entered.set)
                    release_a0.wait()
                return f"a-{idx}"

            t_a0 = asyncio.create_task(sched.run("https://bmc-a", op_a, 0))
            waiters: list[asyncio.Task[str]] = []
            try:
                await a0_entered.wait()
                waiters = [
                    asyncio.create_task(sched.run("https://bmc-a", op_a, i))
                    for i in range(1, 7)
                ]
                await _flush_loop()
                assert pool.submissions == 1
                assert sched.tracked_targets_count() == 1

                assert await sched.run("https://bmc-b", lambda: "b-ok") == "b-ok"
                assert not release_a0.is_set()
                assert pool.submissions == 2
            finally:
                release_a0.set()

            assert await asyncio.gather(t_a0, *waiters) == [f"a-{i}" for i in range(7)]
            assert pool.submissions == 8
            assert sched.tracked_targets_count() == 0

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
            isolated = False

            def slow_bmc(idx: int) -> str:
                with rlock:
                    if idx == 0:
                        loop.call_soon_threadsafe(a0_entered.set)
                        release_a0.wait()
                    return f"a-{idx}"

            async def dispatch(target: str, fn: Callable[[], str]) -> str:
                return await (
                    sched.run(target, fn)
                    if use_scheduler
                    else loop.run_in_executor(pool, fn)
                )

            t_a0 = asyncio.create_task(dispatch("https://bmc-a", lambda: slow_bmc(0)))
            waiters: list[asyncio.Task[str]] = []
            try:
                await a0_entered.wait()
                waiters = [
                    asyncio.create_task(
                        dispatch("https://bmc-a", lambda i=i: slow_bmc(i))
                    )
                    for i in range(1, 5)
                ]
                await _flush_loop()
                subs = pool.submissions
                if use_scheduler:
                    assert await dispatch("https://bmc-b", lambda: "b-ok") == "b-ok"
                    isolated = not release_a0.is_set()
            finally:
                release_a0.set()

            await asyncio.gather(t_a0, *waiters)
            return subs, isolated

    assert asyncio.run(probe(use_scheduler=False)) == (5, False)
    assert asyncio.run(probe(use_scheduler=True)) == (1, True)


@pytest.mark.parametrize("eager", [False, True])
def test_multi_target_concurrency(eager: bool) -> None:
    async def main() -> None:
        with ThreadPoolExecutor(max_workers=4) as executor:
            sched = TargetRequestScheduler(executor=executor)
            barrier = threading.Barrier(4)
            results = await asyncio.gather(
                *[
                    sched.run(
                        f"https://bmc-{i}", lambda n=str(i): (barrier.wait(), n)[1]
                    )
                    for i in range(1, 5)
                ]
            )
            assert results == ["1", "2", "3", "4"]
            assert sched.tracked_targets_count() == 0

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
def test_queued_cancellation_never_dispatches_and_cleans_up(eager: bool) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with _TrackingPool(max_workers=2) as pool:
            sched = TargetRequestScheduler(executor=pool)
            entered = asyncio.Event()
            release = threading.Event()
            executed: list[str] = []

            def op(tag: str) -> str:
                executed.append(tag)
                if tag == "first":
                    loop.call_soon_threadsafe(entered.set)
                    release.wait()
                return tag

            t1 = asyncio.create_task(sched.run("https://bmc-a", op, "first"))
            t2: asyncio.Task[str] | None = None
            t3: asyncio.Task[str] | None = None
            try:
                await entered.wait()
                t2 = asyncio.create_task(sched.run("https://bmc-a", op, "cancelled"))
                t3 = asyncio.create_task(sched.run("https://bmc-a", op, "third"))
                await _flush_loop()
                assert pool.submissions == 1
                t2.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t2
            finally:
                release.set()

            assert await t1 == "first"
            assert t3 is not None and await t3 == "third"
            assert executed == ["first", "third"]
            assert pool.submissions == 2
            assert sched.tracked_targets_count() == 0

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
            overlap = False

            def slow_op() -> str:
                loop.call_soon_threadsafe(t1_started.set)
                release_t1.wait()
                t1_finished.set()
                return "done"

            def second_op() -> bool:
                nonlocal overlap
                loop.call_soon_threadsafe(t2_entered.set)
                overlap = overlap or not t1_finished.is_set()
                return t1_finished.is_set()

            t1 = asyncio.create_task(sched.run("https://bmc-a", slow_op))
            t2: asyncio.Task[bool] | None = None
            try:
                await t1_started.wait()
                t1.cancel()
                t1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t1

                t2 = asyncio.create_task(sched.run("https://bmc-a", second_op))
                await _flush_loop()
                assert not t2.done() and not t2_entered.is_set()
                assert pool.submissions == 1
                assert sched.tracked_targets_count() == 1
            finally:
                release_t1.set()

            assert t2 is not None and await t2 is True
            assert not overlap
            assert pool.submissions == 2
            assert sched.tracked_targets_count() == 0

    _run_case(main, eager=eager)


@pytest.mark.parametrize("eager", [False, True])
def test_backend_exception_and_cancelled_caller_exception(eager: bool) -> None:
    async def main() -> None:
        loop = asyncio.get_running_loop()
        with ThreadPoolExecutor(max_workers=2) as executor:
            sched = TargetRequestScheduler(executor=executor)
            entered = asyncio.Event()
            release = threading.Event()

            with pytest.raises(RuntimeError, match="boom-sync"):
                await sched.run(
                    "https://bmc-a",
                    lambda: (_ for _ in ()).throw(RuntimeError("boom-sync")),
                )
            assert sched.tracked_targets_count() == 0

            def failing_after_cancel() -> None:
                loop.call_soon_threadsafe(entered.set)
                release.wait()
                raise ValueError("boom-after-cancel")

            task = asyncio.create_task(sched.run("https://bmc-a", failing_after_cancel))
            try:
                await entered.wait()
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            finally:
                release.set()

            assert await sched.run("https://bmc-a", lambda: "recovered") == "recovered"
            assert sched.tracked_targets_count() == 0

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
            await task
        await _flush_loop()
        assert sched.tracked_targets_count() == 0

    _run_case(main, eager=eager)


def test_executor_future_cancellation_and_submit_failure_release_gate() -> None:
    async def check_future_cancel() -> None:
        executor = _ControlledExecutor()
        sched = TargetRequestScheduler(executor=executor)
        task = asyncio.create_task(sched.run("https://bmc-a", lambda: "ok"))
        await _flush_loop(1)
        assert executor.pending[0][0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _flush_loop()
        assert sched.tracked_targets_count() == 0

        next_task = asyncio.create_task(sched.run("https://bmc-a", lambda: "next"))
        await _flush_loop(1)
        executor.pending[1][0].set_result("next")
        assert await next_task == "next"
        assert sched.tracked_targets_count() == 0

    class _FailingExecutor(concurrent.futures.Executor):
        def submit(self, fn: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("executor-down")

    async def check_submit_failure() -> None:
        sched = TargetRequestScheduler(executor=_FailingExecutor())
        with pytest.raises(RuntimeError, match="executor-down"):
            await sched.run("https://bmc-a", lambda: 1)
        assert sched.tracked_targets_count() == 0

    asyncio.run(check_future_cancel())
    asyncio.run(check_submit_failure())


def test_loop_shutdown_and_idle_cleanup() -> None:
    sched = TargetRequestScheduler()
    entered = asyncio.Event()
    release, finished = threading.Event(), threading.Event()

    async def shutdown_main() -> None:
        loop = asyncio.get_running_loop()

        def slow() -> str:
            loop.call_soon_threadsafe(entered.set)
            release.wait()
            finished.set()
            return "ok"

        task = asyncio.create_task(sched.run("https://bmc-a", slow))
        try:
            await entered.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    asyncio.run(shutdown_main())
    assert finished.is_set() and sched.tracked_targets_count() == 0

    async def many_targets_main() -> None:
        with ThreadPoolExecutor(max_workers=4) as executor:
            many = TargetRequestScheduler(executor=executor)
            await asyncio.gather(
                *[many.run(f"https://bmc-{i}", lambda x=i: x) for i in range(500)]
            )
            assert many.tracked_targets_count() == 0

            loop = asyncio.get_running_loop()
            e, rel = asyncio.Event(), threading.Event()
            t_hold = asyncio.create_task(
                many.run(
                    "https://bmc-ref",
                    lambda: (loop.call_soon_threadsafe(e.set), rel.wait(), "done")[2],
                )
            )
            try:
                await e.wait()
                t_wait = asyncio.create_task(
                    many.run("https://bmc-ref", lambda: "never")
                )
                await _flush_loop()
                t_wait.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await t_wait
                assert many.tracked_targets_count() == 1
            finally:
                rel.set()
            assert await t_hold == "done" and many.tracked_targets_count() == 0

    _run_case(many_targets_main, eager=False)


@pytest.mark.parametrize("eager", [False, True])
def test_contextvars_and_simultaneous_release_waiter_cancellation(eager: bool) -> None:
    async def main() -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sched = TargetRequestScheduler(executor=pool)
            _CTX_VAR.set("bmc-10.0.0.1")
            assert await sched.run("https://10.0.0.1", _CTX_VAR.get) == "bmc-10.0.0.1"

        executor = _ControlledExecutor()
        ctrl = TargetRequestScheduler(executor=executor)
        t1 = asyncio.create_task(ctrl.run("https://bmc-a", lambda: "t1"))
        if not eager:
            await _flush_loop(1)
        t2 = asyncio.create_task(ctrl.run("https://bmc-a", lambda: "t2"))
        t3 = asyncio.create_task(ctrl.run("https://bmc-a", lambda: "t3"))
        await _flush_loop()
        assert len(executor.pending) == 1

        executor.pending[0][0].set_result("t1")
        t2.cancel()
        assert await t1 == "t1"
        with pytest.raises(asyncio.CancelledError):
            await t2
        await _flush_loop()
        assert len(executor.pending) == 2
        executor.pending[1][0].set_result("t3")
        assert await t3 == "t3"
        assert ctrl.tracked_targets_count() == 0

    _run_case(main, eager=eager)
