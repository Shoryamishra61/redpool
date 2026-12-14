# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Asama Inc.

import json
from unittest.mock import Mock

import pytest

from normalizers.systems.computer_system.hpe import expand_system_response_hpe
from redpool.cache import InMemoryCache
from redpool.proxy import RedfishProxy, ServerMetadata
from redpool.redfish_client import _static_response_for_get

SYSTEM = "/redfish/v1/Systems/1"
CARDS = "/redfish/v1/Chassis/1/PCIeDevices"


@pytest.mark.parametrize(
    ("query", "enrich"),
    [
        ("?$select=PCIeDevices", False),
        ("?$select=PCIeDevices,PCIeFunctionsFoo", False),
        ("?%24select=Name%2CPCIeDevices", False),
        ("?$select=PCIeDevices&$select=Name", False),
        ("", True),
        ("?$select=", True),
        ("?$select=*", True),
        ("?$select=PCIeDevices,PCIeFunctions", True),
        ("?$select=PCIeDevices,PCIeFunctions/Name", True),
        ("?$select=PCIeDevices&$select=PCIeFunctions%40odata.count", True),
    ],
)
def test_device_selection_controls_function_requests(query, enrich):
    devices = [f"{SYSTEM}/PCIeDevices/{i}" for i in (1, 2)]
    collections = [f"{device}/PCIeFunctions" for device in devices]
    functions = [{"@odata.id": f"{path}/1"} for path in collections]
    documents = {
        CARDS: {"Members": [{"@odata.id": f"{CARDS}/{i}"} for i in (1, 2)]},
        **{path: {"Members": [link]} for path, link in zip(collections, functions)},
    }
    client = Mock()
    client.get.side_effect = lambda path, *_: _static_response_for_get(
        path, (json.dumps(documents[path]), None)
    )
    system = {"PCIeDevices": [{"@odata.id": f"{SYSTEM}/PCIeDevices"}]}

    result = expand_system_response_hpe(system, SYSTEM + query, client)

    assert result["PCIeDevices"] == [{"@odata.id": path} for path in devices]
    assert [call.args[0] for call in client.get.call_args_list] == (
        [CARDS, *collections] if enrich else [CARDS]
    )
    if enrich:
        assert result["PCIeFunctions"] == functions
        assert result["PCIeFunctions@odata.count"] == 2
    else:
        assert "PCIeFunctions" not in result
        assert "PCIeFunctions@odata.count" not in result


@pytest.mark.parametrize("fixed_backend", [False, True], ids=["endpoint", "fixed"])
@pytest.mark.parametrize(
    ("query", "enrich"),
    [
        ("?$select=PCIeDevices", False),
        ("?$select=PCIeDevices/Name", False),
        ("?$select=PCIeDevices,PCIeFunctions/Name", True),
        ("?$select=PCIeDevices,PCIeFunctions%2FName", True),
        ("/?$select=PCIeDevices,PCIeFunctions", True),
        ("?$expand=Links/Chassis", True),
        ("?$select=PCIeDevices,*", True),
    ],
)
def test_proxy_hpe_pcie_requests(monkeypatch, fixed_backend, query, enrich):
    devices = [f"{SYSTEM}/PCIeDevices/{i}" for i in (1, 2)]
    cards = [f"{CARDS}/{i}" for i in (1, 2)]
    # Fixed backends route nested requests through the chassis rewrite.
    # Endpoint mode fetches the system collection URLs directly.
    collections = [f"{p}/PCIeFunctions" for p in (cards if fixed_backend else devices)]
    documents = {
        SYSTEM: {
            "@odata.id": SYSTEM,
            "@odata.type": "#ComputerSystem.v1_10_0.ComputerSystem",
            "Id": "1",
            "Name": "Computer System",
            "Links": {"Chassis": [{"@odata.id": "/redfish/v1/Chassis/1"}]},
            "Oem": {
                "Hpe": {"Links": {"PCIDevices": {"@odata.id": f"{SYSTEM}/PCIDevices"}}}
            },
        },
        CARDS: {
            "@odata.id": CARDS,
            "@odata.type": "#PCIeDeviceCollection.PCIeDeviceCollection",
            "Members": [{"@odata.id": path} for path in cards],
        },
        **{
            path: {
                "@odata.id": path,
                "@odata.type": "#PCIeFunctionCollection.PCIeFunctionCollection",
                "Members": [{"@odata.id": f"{path}/1"}],
            }
            for path in collections
        },
    }
    seen = []

    def get(path, *_, **__):
        key = path.partition("?")[0].rstrip("/")
        seen.append(key)
        if key not in documents:
            return Mock(status=404, text="", dict={}, getheader=lambda _: None)
        return _static_response_for_get(path, (json.dumps(documents[key]), None))

    client = Mock(base_url="https://bmc.example.com")
    client.get_base_url.return_value = client.base_url
    client.get.side_effect = get
    meta = ServerMetadata(
        hostname="bmc.example.com", vendor="HPE", model="ProLiant DL360 Gen10"
    )
    proxy = RedfishProxy()
    proxy.objecttype_cache = InMemoryCache(ttl_seconds=60)
    if fixed_backend:
        args = {"backend_client": client, "server_metadata": meta}
    else:
        monkeypatch.setattr(proxy, "_get_client_for_request", lambda *_: (client, meta))
        args = {"redfish_endpoint": client.base_url}

    body, _, status, norm, _ = proxy.proxy_request(SYSTEM + query, **args)
    assert (status, norm) == (200, "normalized")
    assert body["PCIeDevices"] == [{"@odata.id": path} for path in devices]
    assert [path for path in seen if path.endswith("/PCIeFunctions")] == (
        collections if enrich else []
    )
    if enrich:
        assert body["PCIeFunctions"] == [
            {"@odata.id": f"{path}/PCIeFunctions/1"} for path in devices
        ]
    else:
        assert "PCIeFunctions" not in body
        assert "PCIeFunctions@odata.count" not in body
