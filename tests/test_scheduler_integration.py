# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Asama Inc.

"""Deterministic integration tests exercising TargetRequestScheduler via mitm_proxy."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Iterable, Optional, TypeVar
from unittest.mock import MagicMock, patch
from urllib.parse import urlparse

import pytest

from redpool import mitm_proxy
from redpool.mitm_proxy import request as mitm_request
from redpool.proxy import RedfishProxy, ServerMetadata
from redpool.scheduler import TargetRequestScheduler

T = TypeVar("T")
_HANG_TIMEOUT = 10.0


@pytest.fixture(autouse=True)
def _isolated_request_scheduler():
    """Give each integration test a clean scheduler on mitm_proxy."""
    fresh = TargetRequestScheduler()
    with patch.object(mitm_proxy, "request_scheduler", fresh):
        yield fresh
    assert fresh.tracked_targets_count() == 0


def _basic_auth(user: str, password: str) -> str:
    return f"Basic {base64.b64encode(f'{user}:{password}'.encode('utf-8')).decode('ascii')}"


async def _flush_loop(turns: int = 2) -> None:
    """Advance ready callbacks on the running event loop without sleeping."""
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
    """Block a test worker up to _HANG_TIMEOUT; fail cleanly instead of hanging."""
    if not release.wait(timeout=_HANG_TIMEOUT):
        msg = f"Timed out waiting to release {label}"
        worker_errors.append(msg)
        raise AssertionError(msg)


async def _cleanup_tasks(
    tasks: Iterable[asyncio.Task[Any]],
    *,
    cancel_pending: bool,
) -> None:
    """Bound cleanup of lingering tasks without suppressing the primary failure."""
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


class _TrackingPool(ThreadPoolExecutor):
    """ThreadPoolExecutor counting worker submissions."""

    def __init__(self, max_workers: int) -> None:
        super().__init__(max_workers=max_workers)
        self._lock = threading.Lock()
        self.submissions = 0

    def submit(  # type: ignore[override]
        self, fn: Callable[..., T], /, *args: Any, **kwargs: Any
    ) -> Any:
        with self._lock:
            self.submissions += 1
        return super().submit(fn, *args, **kwargs)


def _make_flow(
    url: str,
    *,
    method: str = "GET",
    headers: Optional[dict[str, str]] = None,
    body: bytes = b"",
) -> MagicMock:
    flow = MagicMock()
    flow.request.pretty_url = url
    flow.request.path = urlparse(url).path or "/redfish/v1/Systems/1"
    flow.request.method = method
    flow.request.headers = dict(headers or {})
    flow.request.content = body
    flow.response = None
    return flow


def _json_response(
    payload: Any, *, status: int = 200, headers: Optional[dict[str, str]] = None
) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.dict = payload
    resp.text = json.dumps(payload) if payload is not None else ""
    resp._http_response = None
    lower = {k.lower(): v for k, v in (headers or {}).items()}
    resp.getheader = lambda name: lower.get(name.lower()) if name else None
    return resp


class _StubBaseClient:
    """Minimal mock Redfish client supporting GET/writes."""

    def __init__(
        self,
        base_url: str,
        *,
        responder: Optional[Callable[[str], MagicMock]] = None,
        post_responder: Optional[Callable[[str], MagicMock]] = None,
    ) -> None:
        self.base_url = base_url
        self._responder = responder
        self._post_responder = post_responder
        self._session = MagicMock()

    def get_base_url(self) -> str:
        return self.base_url

    def login(self, auth=None) -> None:
        return None

    def get(self, path: str, args=None, headers=None):
        if self._responder is not None:
            return self._responder(path)
        return _json_response(
            {"@odata.id": path, "@odata.type": "#ServiceRoot.v1_0_0.ServiceRoot"}
        )

    def post(self, path: str, body=None, headers=None, **kwargs):
        assert self._post_responder is not None
        return self._post_responder(path)


def _system_response(path: str) -> MagicMock:
    if path.split("?", 1)[0].rstrip("/") == "/redfish/v1/Systems/1":
        return _json_response(
            {
                "@odata.id": "/redfish/v1/Systems/1",
                "@odata.type": "#ComputerSystem.v1_20_0.ComputerSystem",
                "Id": "1",
                "Manufacturer": "Dell Inc.",
                "Model": "PowerEdge R740",
                "PowerState": "On",
            }
        )
    return _json_response(
        {
            "@odata.id": path,
            "@odata.type": "#ProcessorCollection.ProcessorCollection",
            "Members": [],
        }
    )


def test_cross_bmc_progress_through_mitm_request_under_constrained_executor() -> None:
    """Slow-BMC waiters stay out of executor threads so healthy BMCs make progress."""
    proxy = RedfishProxy()

    async def main() -> None:
        loop = asyncio.get_running_loop()
        a_entered, release_a = asyncio.Event(), threading.Event()
        worker_errors: list[str] = []
        a_calls = 0

        def slow_get(path: str) -> MagicMock:
            nonlocal a_calls
            if path.split("?", 1)[0] == "/redfish/v1/Systems/1":
                a_calls += 1
                if a_calls == 1:
                    loop.call_soon_threadsafe(a_entered.set)
                    _wait_release(release_a, worker_errors, "slow_get")
            return _system_response(path)

        client_a = _StubBaseClient("http://192.0.2.10:8000", responder=slow_get)
        client_b = _StubBaseClient("http://192.0.2.20:8000", responder=_system_response)
        meta_a = ServerMetadata(
            hostname="192.0.2.10", vendor="Dell", model="PowerEdge R740"
        )
        meta_b = ServerMetadata(
            hostname="192.0.2.20", vendor="Dell", model="PowerEdge R740"
        )

        with (
            patch("redpool.mitm_proxy.redfish_proxy", proxy),
            patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", ""),
            patch.object(
                proxy,
                "_get_client_for_request",
                side_effect=lambda u, h=None: (
                    (client_a, meta_a) if "192.0.2.10" in u else (client_b, meta_b)
                ),
            ),
        ):
            with _TrackingPool(max_workers=2) as pool:
                loop.set_default_executor(pool)
                t_slow = asyncio.create_task(
                    mitm_request(
                        _make_flow("http://192.0.2.10:8000/redfish/v1/Systems/1?slow=0")
                    )
                )
                waiters: list[asyncio.Task[None]] = []
                healthy = _make_flow(
                    "http://192.0.2.20:8000/redfish/v1/Systems/1?healthy=1"
                )
                completed = False
                try:
                    await asyncio.wait_for(a_entered.wait(), timeout=_HANG_TIMEOUT)
                    waiters = [
                        asyncio.create_task(
                            mitm_request(
                                _make_flow(
                                    f"http://192.0.2.10:8000/redfish/v1/Systems/1?slow={i}"
                                )
                            )
                        )
                        for i in range(1, 5)
                    ]
                    await _flush_loop()
                    assert pool.submissions == 1
                    assert mitm_proxy.request_scheduler.tracked_targets_count() == 1

                    await asyncio.wait_for(mitm_request(healthy), timeout=_HANG_TIMEOUT)
                    assert not release_a.is_set()
                    assert pool.submissions == 2

                    release_a.set()
                    await asyncio.wait_for(
                        asyncio.gather(t_slow, *waiters), timeout=_HANG_TIMEOUT
                    )
                    assert not worker_errors, worker_errors
                    assert pool.submissions == 6
                    assert (
                        healthy.response is not None
                        and healthy.response.status_code == 200
                    )
                    assert (
                        healthy.response.headers.get("X-Redpool-Status") == "normalized"
                    )
                    assert mitm_proxy.request_scheduler.tracked_targets_count() == 0
                    completed = True
                finally:
                    release_a.set()
                    await _cleanup_tasks(
                        [t_slow, *waiters], cancel_pending=not completed
                    )

    asyncio.run(main())


def test_cancellation_preserves_write_non_duplication_and_cache_invalidation() -> None:
    """Queued cancel avoids dispatch; mid-flight POST cancel keeps gate locked until done."""
    proxy = RedfishProxy()

    async def main() -> None:
        loop = asyncio.get_running_loop()
        posts: list[str] = []
        get_paths: list[str] = []
        worker_errors: list[str] = []
        post_entered, follow_entered = asyncio.Event(), asyncio.Event()
        release_post = threading.Event()
        power_state = "On"

        def on_get(path: str) -> MagicMock:
            get_paths.append(path)
            if path == "/redfish/v1/Systems/1" and len(posts) == 1:
                loop.call_soon_threadsafe(follow_entered.set)
            if path in ("/redfish/v1", "/redfish/v1/"):
                return _json_response(
                    {"@odata.id": path, "Vendor": "Dell", "Product": "R740"}
                )
            if path == "/redfish/v1/Systems":
                return _json_response(
                    {"Members": [{"@odata.id": "/redfish/v1/Systems/1"}]}
                )
            if path == "/redfish/v1/Systems/1":
                return _json_response(
                    {
                        "@odata.id": path,
                        "@odata.type": "#ComputerSystem.v1_20_0.ComputerSystem",
                        "Id": "1",
                        "Manufacturer": "Dell Inc.",
                        "Model": "PowerEdge R740",
                        "PowerState": power_state,
                    }
                )
            return _json_response(
                {
                    "@odata.id": path,
                    "@odata.type": "#ProcessorCollection.ProcessorCollection",
                    "Members": [],
                }
            )

        def on_post(path: str) -> MagicMock:
            nonlocal power_state
            posts.append(path)
            loop.call_soon_threadsafe(post_entered.set)
            _wait_release(release_post, worker_errors, "action-post")
            power_state = "Off"
            return _json_response({"Id": "reset-ok"}, status=200)

        with (
            patch("redpool.mitm_proxy.redfish_proxy", proxy),
            patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", ""),
            patch(
                "redpool.proxy.redfish.redfish_client",
                side_effect=lambda **kw: _StubBaseClient(
                    kw["base_url"], responder=on_get, post_responder=on_post
                ),
            ),
            patch("redpool.proxy.limit_session_to_one_connection"),
        ):
            with _TrackingPool(max_workers=2) as pool:
                loop.set_default_executor(pool)
                # Populate cache; verify second GET hits cache without touching upstream.
                f_get1 = _make_flow("https://192.0.2.60/redfish/v1/Systems/1")
                f_get2 = _make_flow("https://192.0.2.60/redfish/v1/Systems/1")
                await asyncio.wait_for(mitm_request(f_get1), timeout=_HANG_TIMEOUT)
                await asyncio.wait_for(mitm_request(f_get2), timeout=_HANG_TIMEOUT)
                assert (
                    get_paths.count("/redfish/v1/Systems/1") == 1
                )  # uncached resource fetched once
                assert json.loads(f_get2.response.content)["PowerState"] == "On"

                t_reset = asyncio.create_task(
                    mitm_request(
                        _make_flow(
                            "https://192.0.2.60/redfish/v1/Systems/1/Actions/ComputerSystem.Reset",
                            method="POST",
                            body=b'{"ResetType":"GracefulShutdown"}',
                        )
                    )
                )
                follow_get = _make_flow("https://192.0.2.60/redfish/v1/Systems/1")
                t_queued: asyncio.Task[None] | None = None
                t_follow: asyncio.Task[None] | None = None
                completed = False
                try:
                    await asyncio.wait_for(post_entered.wait(), timeout=_HANG_TIMEOUT)
                    t_queued = asyncio.create_task(
                        mitm_request(
                            _make_flow("https://192.0.2.60/redfish/v1/Systems/1?q=drop")
                        )
                    )
                    t_follow = asyncio.create_task(mitm_request(follow_get))
                    subs_with_post = pool.submissions
                    await _flush_loop()

                    # Cancel queued waiter before dispatch and cancel running POST caller.
                    t_queued.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(t_queued, timeout=_HANG_TIMEOUT)
                    t_reset.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await asyncio.wait_for(t_reset, timeout=_HANG_TIMEOUT)

                    # Follow-up GET must wait until the in-flight POST releases the target gate.
                    await _flush_loop()
                    assert not t_follow.done() and not follow_entered.is_set()
                    assert pool.submissions == subs_with_post

                    release_post.set()
                    await asyncio.wait_for(t_follow, timeout=_HANG_TIMEOUT)
                    assert not worker_errors, worker_errors
                    assert follow_get.response.status_code == 200
                    assert (
                        json.loads(follow_get.response.content)["PowerState"] == "Off"
                    )
                    assert posts == [
                        "/redfish/v1/Systems/1/Actions/ComputerSystem.Reset"
                    ]
                    assert not any("q=drop" in p for p in get_paths)
                    assert mitm_proxy.request_scheduler.tracked_targets_count() == 0
                    completed = True
                finally:
                    release_post.set()
                    await _cleanup_tasks(
                        [t for t in (t_reset, t_queued, t_follow) if t is not None],
                        cancel_pending=not completed,
                    )

    asyncio.run(main())


def test_fixed_backend_url_credential_stripping_and_scope_isolation() -> None:
    """REDPOOL_BACKEND_URL strips embedded userinfo cleanly and keeps auth caches isolated."""
    seen_targets: list[str] = []
    created_users: list[Optional[str]] = []
    upstream_gets: list[tuple[str, str]] = []
    orig_sched = mitm_proxy.request_scheduler
    orig_run = orig_sched.run

    async def spy_run(base_url: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        seen_targets.append(base_url)
        return await orig_run(base_url, fn, *args, **kwargs)

    proxy = RedfishProxy()

    def client_factory(**kwargs: Any) -> _StubBaseClient:
        user = kwargs.get("username")
        created_users.append(user)
        label = user or "anon"

        def on_get(path: str) -> MagicMock:
            upstream_gets.append((label, path))
            return _json_response(
                {
                    "@odata.id": path,
                    "@odata.type": "#MessageRegistryFile.v1_0_0.MessageRegistryFile",
                    "Id": f"reg-{label}",
                }
            )

        return _StubBaseClient(kwargs["base_url"], responder=on_get)

    async def main() -> None:
        with (
            patch.object(orig_sched, "run", side_effect=spy_run),
            patch("redpool.mitm_proxy.redfish_proxy", proxy),
            patch(
                "redpool.mitm_proxy.REDPOOL_BACKEND_URL",
                "http://envuser:envpw@[::1]:19999/",
            ),
            patch("redpool.proxy.redfish.redfish_client", side_effect=client_factory),
            patch("redpool.proxy.limit_session_to_one_connection"),
            patch.object(
                proxy,
                "_extract_server_metadata",
                return_value=ServerMetadata(
                    hostname="::1", vendor="Dell", model="PowerEdge R740"
                ),
            ),
        ):
            flows = [
                _make_flow(
                    "https://BMC-A.example/redfish/v1/Registries/Base",
                    headers={"Authorization": _basic_auth("alice", "pw1")},
                ),
                _make_flow(
                    "https://bmc-b.example/redfish/v1/Registries/Base",
                    headers={"Authorization": _basic_auth("bob", "pw2")},
                ),
                _make_flow("https://bmc-c.example/redfish/v1/Registries/Base"),
            ]
            cached = [
                _make_flow(
                    "https://BMC-A.example/redfish/v1/Registries/Base",
                    headers={"Authorization": _basic_auth("alice", "pw1")},
                ),
                _make_flow(
                    "https://bmc-b.example/redfish/v1/Registries/Base",
                    headers={"Authorization": _basic_auth("bob", "pw2")},
                ),
                _make_flow("https://bmc-c.example/redfish/v1/Registries/Base"),
            ]
            await asyncio.wait_for(
                asyncio.gather(*[mitm_request(f) for f in flows]), timeout=_HANG_TIMEOUT
            )
            await asyncio.wait_for(
                asyncio.gather(*[mitm_request(f) for f in cached]),
                timeout=_HANG_TIMEOUT,
            )

            for expected, f1, f2 in zip(
                ("reg-alice", "reg-bob", "reg-anon"), flows, cached
            ):
                assert f1.response.status_code == 200 and f2.response.status_code == 200
                assert json.loads(f1.response.content)["Id"] == expected
                assert json.loads(f2.response.content)["Id"] == expected
            assert orig_sched.tracked_targets_count() == 0

    asyncio.run(main())
    assert seen_targets == ["http://[::1]:19999"] * 6
    assert set(u or "anon" for u in created_users) == {"alice", "anon", "bob"}
    assert sorted(
        c for c in upstream_gets if c[1] == "/redfish/v1/Registries/Base"
    ) == [
        ("alice", "/redfish/v1/Registries/Base"),
        ("anon", "/redfish/v1/Registries/Base"),
        ("bob", "/redfish/v1/Registries/Base"),
    ]


def test_direct_target_key_matches_proxy_request_base_url_and_excludes_credentials() -> (
    None
):
    """Scheduler key matches RedfishProxy._bmc_io_lock(base_url) with zero credentials."""
    seen_targets, locked_urls = [], []
    orig_sched = mitm_proxy.request_scheduler
    orig_run = orig_sched.run

    async def spy_run(base_url: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
        seen_targets.append(base_url)
        return await orig_run(base_url, fn, *args, **kwargs)

    proxy = RedfishProxy()
    orig_lock = proxy._bmc_io_lock

    def spy_lock(base_url: str):
        locked_urls.append(base_url)
        return orig_lock(base_url)

    async def main() -> None:
        with (
            patch.object(orig_sched, "run", side_effect=spy_run),
            patch.object(proxy, "_bmc_io_lock", side_effect=spy_lock),
            patch.object(
                proxy,
                "_proxy_request_locked",
                return_value=(
                    {"Id": "1"},
                    ServerMetadata(hostname="bmc", vendor="Dell", model="R740"),
                    200,
                    "passthrough",
                    {},
                ),
            ),
            patch("redpool.mitm_proxy.redfish_proxy", proxy),
            patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", ""),
        ):
            await asyncio.wait_for(
                asyncio.gather(
                    mitm_request(
                        _make_flow(
                            "https://secretuser:secretpass@BMC-1.Example:8000/redfish/v1/Systems/1",
                            headers={
                                "Authorization": _basic_auth("alice", "pw1"),
                                "X-Auth-Token": "tok-xyz",
                            },
                        )
                    ),
                    mitm_request(
                        _make_flow("https://bmc-1.example:8000/redfish/v1/Systems/1")
                    ),
                    mitm_request(
                        _make_flow("https://bmc-1.example:8001/redfish/v1/Systems/1")
                    ),
                    mitm_request(
                        _make_flow("https://bmc-1.example/redfish/v1/Systems/1")
                    ),
                ),
                timeout=_HANG_TIMEOUT,
            )
            assert orig_sched.tracked_targets_count() == 0

    asyncio.run(main())
    expected = [
        "https://bmc-1.example",
        "https://bmc-1.example:8000",
        "https://bmc-1.example:8000",
        "https://bmc-1.example:8001",
    ]
    assert sorted(seen_targets) == expected and sorted(locked_urls) == expected
    assert all(
        s not in key
        for key in seen_targets
        for s in ("secret", "alice", "tok", "Basic")
    )


def test_bmc_target_contextvar_propagates_into_executor_thread() -> None:
    """Executor workers receive the originating flow's _bmc_target ContextVar."""
    observed: list[tuple[str, str]] = []

    async def capture(url: str, fixed: str = "") -> None:
        proxy = RedfishProxy()
        with (
            patch("redpool.mitm_proxy.redfish_proxy", proxy),
            patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", fixed),
            patch.object(
                proxy,
                "proxy_request",
                side_effect=lambda **kw: (
                    observed.append(
                        (kw["redfish_endpoint"], mitm_proxy._bmc_target.get())
                    ),
                    (
                        {"Id": "1"},
                        ServerMetadata(hostname="bmc", vendor="Dell", model="R740"),
                        200,
                        "passthrough",
                        {},
                    ),
                )[1],
            ),
        ):
            await asyncio.wait_for(mitm_request(_make_flow(url)), timeout=_HANG_TIMEOUT)

    async def main() -> None:
        await capture("http://192.0.2.10:8000/redfish/v1/Systems/1")
        await capture("https://192.0.2.20:8443/redfish/v1/Systems/1")
        await capture(
            "https://ignored.example/redfish/v1/Systems/1",
            fixed="http://127.0.0.1:19999",
        )

    asyncio.run(main())
    assert set(observed) == {
        ("http://192.0.2.10:8000", "192.0.2.10:8000"),
        ("https://192.0.2.20:8443", "192.0.2.20:8443"),
        ("http://127.0.0.1:19999", "http://127.0.0.1:19999"),
    }


def test_recursive_hpe_expander_through_mitm_request() -> None:
    """Recursive proxy_request inside HPE normalizer re-enters _bmc_io_lock cleanly."""
    proxy = RedfishProxy()
    calls: list[str] = []

    def hpe_get(path: str) -> MagicMock:
        calls.append(path)
        if path == "/redfish/v1/Systems/1":
            return _json_response(
                {
                    "@odata.id": "/redfish/v1/Systems/1",
                    "@odata.type": "#ComputerSystem.v1_20_0.ComputerSystem",
                    "Id": "1",
                    "Manufacturer": "HPE",
                    "Model": "ProLiant DL380 Gen10",
                    "PowerState": "On",
                    "PCIeDevices": [
                        {"@odata.id": "/redfish/v1/Systems/1/PCIeDevices/1"}
                    ],
                }
            )
        if path.endswith("/PCIeFunctions"):
            return _json_response(
                {
                    "@odata.id": path,
                    "@odata.type": "#PCIeFunctionCollection.PCIeFunctionCollection",
                    "Members": [
                        {
                            "@odata.id": "/redfish/v1/Systems/1/PCIeDevices/1/PCIeFunctions/1"
                        }
                    ],
                }
            )
        return _json_response(
            {
                "@odata.id": path,
                "@odata.type": "#ProcessorCollection.ProcessorCollection",
                "Members": [],
            }
        )

    client = _StubBaseClient("https://192.0.2.50", responder=hpe_get)
    meta = ServerMetadata(
        hostname="192.0.2.50", vendor="HPE", model="ProLiant DL380 Gen10"
    )

    async def main() -> None:
        flow = _make_flow("https://192.0.2.50/redfish/v1/Systems/1")
        with (
            patch("redpool.mitm_proxy.redfish_proxy", proxy),
            patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", ""),
            patch.object(proxy, "_get_client_for_request", return_value=(client, meta)),
        ):
            await asyncio.wait_for(mitm_request(flow), timeout=_HANG_TIMEOUT)
        assert flow.response.status_code == 200
        assert flow.response.headers.get("X-Redpool-Status") == "normalized"
        assert json.loads(flow.response.content)["PCIeFunctions"] == [
            {"@odata.id": "/redfish/v1/Systems/1/PCIeDevices/1/PCIeFunctions/1"}
        ]
        assert mitm_proxy.request_scheduler.tracked_targets_count() == 0

    asyncio.run(main())
    assert any(path.endswith("/PCIeFunctions") for path in calls)
