# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Asama Inc.

"""Deterministic integration tests exercising TargetRequestScheduler via mitm_proxy."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional, TypeVar
from unittest.mock import MagicMock, patch
from urllib.parse import urlparse

import pytest

from redpool import mitm_proxy
from redpool.mitm_proxy import request as mitm_request
from redpool.proxy import RedfishProxy, ServerMetadata
from redpool.shard_supervisor import stable_shard_index

T = TypeVar("T")


def _basic_auth(user: str, password: str) -> str:
    return f"Basic {base64.b64encode(f'{user}:{password}'.encode('utf-8')).decode('ascii')}"


async def _flush_loop(turns: int = 2) -> None:
    """Advance ready callbacks on the running event loop without sleeping."""
    loop = asyncio.get_running_loop()
    for _ in range(turns):
        marker: asyncio.Future[None] = loop.create_future()
        loop.call_soon(marker.set_result, None)
        await marker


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
    """Minimal mock Redfish client supporting GET/writes and optional gate blocking."""

    def __init__(
        self,
        base_url: str,
        *,
        responder: Optional[Callable[[str], MagicMock]] = None,
        write_responder: Optional[Callable[[str, str], MagicMock]] = None,
    ) -> None:
        self.base_url = base_url
        self._responder = responder
        self._write_responder = write_responder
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

    def _do_write(self, method: str, path: str, **kwargs: Any):
        assert self._write_responder is not None
        return self._write_responder(method, path)

    def post(self, path: str, body=None, headers=None, **kwargs):
        return self._do_write("POST", path, **kwargs)

    def patch(self, path: str, body=None, headers=None, **kwargs):
        return self._do_write("PATCH", path, **kwargs)

    def put(self, path: str, body=None, headers=None, **kwargs):
        return self._do_write("PUT", path, **kwargs)

    def delete(self, path: str, headers=None, **kwargs):
        return self._do_write("DELETE", path, **kwargs)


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
        a_calls = 0

        def slow_get(path: str) -> MagicMock:
            nonlocal a_calls
            if path.split("?", 1)[0] == "/redfish/v1/Systems/1":
                a_calls += 1
                if a_calls == 1:
                    loop.call_soon_threadsafe(a_entered.set)
                    release_a.wait()
            return _system_response(path)

        client_a = _StubBaseClient("http://192.0.2.10:8000", responder=slow_get)
        client_b = _StubBaseClient("http://192.0.2.20:8000", responder=_system_response)
        meta_a = ServerMetadata(
            hostname="192.0.2.10", vendor="Dell", model="PowerEdge R740"
        )
        meta_b = ServerMetadata(
            hostname="192.0.2.20", vendor="Dell", model="PowerEdge R740"
        )

        with _TrackingPool(max_workers=2) as pool:
            loop.set_default_executor(pool)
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
                t_slow = asyncio.create_task(
                    mitm_request(
                        _make_flow("http://192.0.2.10:8000/redfish/v1/Systems/1?slow=0")
                    )
                )
                waiters: list[asyncio.Task[None]] = []
                healthy = _make_flow(
                    "http://192.0.2.20:8000/redfish/v1/Systems/1?healthy=1"
                )
                try:
                    await a_entered.wait()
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

                    await mitm_request(healthy)
                    assert not release_a.is_set()
                    assert pool.submissions == 2
                finally:
                    release_a.set()

                await asyncio.gather(t_slow, *waiters)
                assert pool.submissions == 6
                assert (
                    healthy.response is not None and healthy.response.status_code == 200
                )
                assert healthy.response.headers.get("X-Redpool-Status") == "normalized"
                assert mitm_proxy.request_scheduler.tracked_targets_count() == 0

    asyncio.run(main())


def test_same_target_serialization_and_cancellation_through_mitm_request() -> None:
    """Queued and in-flight cancellations through mitm_request preserve per-BMC serialization."""
    proxy = RedfishProxy()

    async def main() -> None:
        loop = asyncio.get_running_loop()
        first_entered, follow_entered = asyncio.Event(), asyncio.Event()
        release_first = threading.Event()
        active, max_active, queries = 0, 0, []
        guard = threading.Lock()

        def monitored(**kwargs: Any):
            nonlocal active, max_active
            with guard:
                active += 1
                max_active = max(max_active, active)
                queries.append(kwargs["path"])
            try:
                if kwargs["path"].endswith("req=first"):
                    loop.call_soon_threadsafe(first_entered.set)
                    release_first.wait()
                elif kwargs["path"].endswith("req=follow"):
                    loop.call_soon_threadsafe(follow_entered.set)
                return (
                    {"Id": "1"},
                    ServerMetadata(hostname="192.0.2.10", vendor="Dell", model="R740"),
                    200,
                    "normalized",
                    {},
                )
            finally:
                with guard:
                    active -= 1

        with _TrackingPool(max_workers=2) as pool:
            loop.set_default_executor(pool)
            with (
                patch("redpool.mitm_proxy.redfish_proxy", proxy),
                patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", ""),
                patch.object(proxy, "proxy_request", side_effect=monitored),
            ):
                t_first = asyncio.create_task(
                    mitm_request(
                        _make_flow(
                            "http://192.0.2.10:8000/redfish/v1/Systems/1?req=first"
                        )
                    )
                )
                follow = _make_flow(
                    "http://192.0.2.10:8000/redfish/v1/Systems/1?req=follow"
                )
                t_follow: asyncio.Task[None] | None = None
                try:
                    await first_entered.wait()
                    t_queued = asyncio.create_task(
                        mitm_request(
                            _make_flow(
                                "http://192.0.2.10:8000/redfish/v1/Systems/1?req=queued"
                            )
                        )
                    )
                    t_follow = asyncio.create_task(mitm_request(follow))
                    await _flush_loop()
                    assert pool.submissions == 1

                    t_queued.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await t_queued
                    t_first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await t_first

                    await _flush_loop()
                    assert not t_follow.done() and not follow_entered.is_set()
                    assert pool.submissions == 1
                finally:
                    release_first.set()

                assert t_follow is not None
                await t_follow
                assert (
                    follow.response.status_code == 200
                    and max_active == 1
                    and pool.submissions == 2
                )
                assert queries == [
                    "/redfish/v1/Systems/1?req=first",
                    "/redfish/v1/Systems/1?req=follow",
                ]
                assert mitm_proxy.request_scheduler.tracked_targets_count() == 0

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
            await asyncio.gather(*[mitm_request(f) for f in flows])
            await asyncio.gather(*[mitm_request(f) for f in cached])

            for expected, f1, f2 in zip(
                ("reg-alice", "reg-bob", "reg-anon"), flows, cached
            ):
                assert f1.response.status_code == 200 and f2.response.status_code == 200
                assert json.loads(f1.response.content)["Id"] == expected
                assert json.loads(f2.response.content)["Id"] == expected
            assert orig_sched.tracked_targets_count() == 0

    asyncio.run(main())
    # Scheduler key strips embedded userinfo cleanly while preserving IPv6 brackets.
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
            await asyncio.gather(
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
                mitm_request(_make_flow("https://bmc-1.example/redfish/v1/Systems/1")),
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
            await mitm_request(_make_flow(url))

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
            await mitm_request(flow)
        assert flow.response.status_code == 200
        assert flow.response.headers.get("X-Redpool-Status") == "normalized"
        assert json.loads(flow.response.content)["PCIeFunctions"] == [
            {"@odata.id": "/redfish/v1/Systems/1/PCIeDevices/1/PCIeFunctions/1"}
        ]
        assert mitm_proxy.request_scheduler.tracked_targets_count() == 0

    asyncio.run(main())
    assert any(path.endswith("/PCIeFunctions") for path in calls)


def test_write_methods_cache_invalidation_and_cancel_non_duplication() -> None:
    """Writes run once without duplication, invalidate cached GETs, and keep headers."""
    proxy = RedfishProxy()

    async def main() -> None:
        loop = asyncio.get_running_loop()
        writes, get_paths = [], []
        post_entered, follow_entered = asyncio.Event(), asyncio.Event()
        release_post = threading.Event()

        def on_get(path: str) -> MagicMock:
            get_paths.append(path)
            if path == "/redfish/v1/Registries/Base" and len(get_paths) > 1:
                loop.call_soon_threadsafe(follow_entered.set)
            if path in ("/redfish/v1", "/redfish/v1/"):
                return _json_response(
                    {
                        "@odata.id": "/redfish/v1/",
                        "Vendor": "Supermicro",
                        "Product": "X11",
                    }
                )
            if path == "/redfish/v1/Systems":
                return _json_response(
                    {"Members": [{"@odata.id": "/redfish/v1/Systems/1"}]}
                )
            if path == "/redfish/v1/Systems/1":
                return _json_response({"Manufacturer": "Supermicro", "Model": "X11"})
            seq = get_paths.count("/redfish/v1/Registries/Base")
            return _json_response(
                {
                    "@odata.id": path,
                    "@odata.type": "#MessageRegistryFile.v1_0_0.MessageRegistryFile",
                    "Id": f"v{seq}",
                }
            )

        def on_write(method: str, path: str) -> MagicMock:
            writes.append((method, path))
            if method == "POST" and path.endswith("/Actions/ComputerSystem.Reset"):
                loop.call_soon_threadsafe(post_entered.set)
                release_post.wait()
                return _json_response({"Id": "reset-ok"}, status=200)
            if method == "POST":
                return _json_response(
                    {"Id": "created"},
                    status=201,
                    headers={
                        "Location": "/redfish/v1/SessionService/Sessions/9",
                        "X-Auth-Token": "tok-123",
                    },
                )
            if method == "DELETE":
                return _json_response(None, status=204)
            return _json_response({"Id": method.lower()}, status=200)

        with _TrackingPool(max_workers=2) as pool:
            loop.set_default_executor(pool)
            with (
                patch("redpool.mitm_proxy.redfish_proxy", proxy),
                patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", ""),
                patch(
                    "redpool.proxy.redfish.redfish_client",
                    side_effect=lambda **kw: _StubBaseClient(
                        kw["base_url"], responder=on_get, write_responder=on_write
                    ),
                ),
                patch("redpool.proxy.limit_session_to_one_connection"),
            ):
                f_get1 = _make_flow("https://192.0.2.60/redfish/v1/Registries/Base")
                f_get2 = _make_flow("https://192.0.2.60/redfish/v1/Registries/Base")
                await mitm_request(f_get1)
                await mitm_request(f_get2)
                assert get_paths.count("/redfish/v1/Registries/Base") == 1
                assert json.loads(f_get2.response.content)["Id"] == "v1"

                f_patch = _make_flow(
                    "https://192.0.2.60/redfish/v1/Registries/Base",
                    method="PATCH",
                    body=b"{}",
                )
                await mitm_request(f_patch)
                assert f_patch.response.status_code == 200

                f_get3 = _make_flow("https://192.0.2.60/redfish/v1/Registries/Base")
                await mitm_request(f_get3)
                assert get_paths.count("/redfish/v1/Registries/Base") == 2
                assert json.loads(f_get3.response.content)["Id"] == "v2"

                f_post = _make_flow(
                    "https://192.0.2.60/redfish/v1/SessionService/Sessions",
                    method="POST",
                    body=b"{}",
                )
                f_put = _make_flow(
                    "https://192.0.2.60/redfish/v1/Registries/Base",
                    method="PUT",
                    body=b"{}",
                )
                f_del = _make_flow(
                    "https://192.0.2.60/redfish/v1/SessionService/Sessions/9",
                    method="DELETE",
                )
                await mitm_request(f_post)
                await mitm_request(f_put)
                await mitm_request(f_del)
                assert (
                    f_post.response.status_code,
                    f_put.response.status_code,
                    f_del.response.status_code,
                ) == (201, 200, 204)
                assert (
                    f_post.response.headers.get("Location")
                    == "/redfish/v1/SessionService/Sessions/9"
                )
                assert f_post.response.headers.get("X-Auth-Token") == "tok-123"

                t_reset = asyncio.create_task(
                    mitm_request(
                        _make_flow(
                            "https://192.0.2.60/redfish/v1/Systems/1/Actions/ComputerSystem.Reset",
                            method="POST",
                            body=b'{"ResetType":"GracefulRestart"}',
                        )
                    )
                )
                follow_get = _make_flow("https://192.0.2.60/redfish/v1/Registries/Base")
                t_follow: asyncio.Task[None] | None = None
                try:
                    await post_entered.wait()
                    t_reset.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await t_reset

                    subs_before = pool.submissions
                    follow_entered.clear()
                    t_follow = asyncio.create_task(mitm_request(follow_get))
                    await _flush_loop()
                    assert not t_follow.done() and not follow_entered.is_set()
                    assert pool.submissions == subs_before
                finally:
                    release_post.set()

                assert t_follow is not None
                await t_follow
                assert follow_get.response.status_code == 200
                assert writes == [
                    ("PATCH", "/redfish/v1/Registries/Base"),
                    ("POST", "/redfish/v1/SessionService/Sessions"),
                    ("PUT", "/redfish/v1/Registries/Base"),
                    ("DELETE", "/redfish/v1/SessionService/Sessions/9"),
                    ("POST", "/redfish/v1/Systems/1/Actions/ComputerSystem.Reset"),
                ]
                assert mitm_proxy.request_scheduler.tracked_targets_count() == 0

    asyncio.run(main())


def test_sharded_same_worker_collision_isolated_by_scheduler() -> None:
    """Two distinct BMCs hashing to the same shard worker do not starve each other."""
    shard0 = [
        f"192.0.2.{i}:8000"
        for i in range(1, 50)
        if stable_shard_index(f"192.0.2.{i}:8000", 4) == 0
    ][:2]
    assert len(shard0) == 2
    slow_auth, healthy_auth = shard0

    proxy = RedfishProxy()

    async def main() -> None:
        loop = asyncio.get_running_loop()
        slow_entered, release_slow = asyncio.Event(), threading.Event()
        slow_calls = 0

        def make_client(**kw: Any) -> _StubBaseClient:
            base = kw["base_url"]

            def responder(path: str) -> MagicMock:
                nonlocal slow_calls
                if slow_auth in base and path.startswith("/redfish/v1"):
                    slow_calls += 1
                    if slow_calls == 1:
                        loop.call_soon_threadsafe(slow_entered.set)
                        release_slow.wait()
                return _json_response(
                    {
                        "@odata.id": path,
                        "@odata.type": "#ServiceRoot.v1_0_0.ServiceRoot",
                        "Vendor": "Dell",
                    }
                )

            return _StubBaseClient(base, responder=responder)

        with _TrackingPool(max_workers=2) as pool:
            loop.set_default_executor(pool)
            with (
                patch("redpool.mitm_proxy.redfish_proxy", proxy),
                patch("redpool.mitm_proxy.REDPOOL_BACKEND_URL", ""),
                patch("redpool.proxy.redfish.redfish_client", side_effect=make_client),
                patch("redpool.proxy.limit_session_to_one_connection"),
            ):
                t_slow0 = asyncio.create_task(
                    mitm_request(_make_flow(f"http://{slow_auth}/redfish/v1/"))
                )
                waiters: list[asyncio.Task[None]] = []
                healthy = _make_flow(f"http://{healthy_auth}/redfish/v1/")
                try:
                    await slow_entered.wait()
                    waiters = [
                        asyncio.create_task(
                            mitm_request(
                                _make_flow(f"http://{slow_auth}/redfish/v1/?w={i}")
                            )
                        )
                        for i in range(4)
                    ]
                    await _flush_loop()
                    assert pool.submissions == 1

                    await mitm_request(healthy)
                    assert not release_slow.is_set()
                    assert pool.submissions == 2
                finally:
                    release_slow.set()

                await asyncio.gather(t_slow0, *waiters)
                assert healthy.response.status_code == 200
                assert mitm_proxy.request_scheduler.tracked_targets_count() == 0

    asyncio.run(main())
