"""Setting only a key's account picks a login. It never changes which MCP servers the key reaches."""

import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.auth_accounts import (
    LICENSED,
    Cluster,
    Tickets,
    account_cluster,
    key_holder,
    permission_of,
    tickets_server,
    use_cluster_database,
)
from integration._support.client import Gateway, Scenario, object_value, string_value
from integration._support.mcp import McpCaller, tool_calls
from pydantic import JsonValue, TypeAdapter

_HEADERS: Final = TypeAdapter(dict[bytes, bytes])
_DEFAULT: Final = "Bearer default-bearer"
_REFUSED: Final = None


@pytest.fixture(scope="module")
def cluster(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Cluster]:
    sections: Final = {"general_settings": {"user_url_allowed_hosts": ["127.0.0.1"]}}
    with account_cluster(tmp_path_factory.mktemp("account-reach"), sections=sections) as value:
        yield value


@pytest.fixture
def pod(cluster: Cluster, monkeypatch: pytest.MonkeyPatch) -> Gateway:
    use_cluster_database(cluster, monkeypatch)
    return cluster.pod


@pytest.fixture
def scenario(pod: Gateway) -> Iterator[Scenario]:
    with pod.scenario() as value:
        yield value


@dataclass(frozen=True, slots=True)
class Fleet:
    """Three servers a team grants and one it doesn't, each with a default login and two accounts."""

    github: Tickets
    slack: Tickets
    linear: Tickets
    jira: Tickets
    team: str

    def servers(self) -> tuple[Tickets, ...]:
        return self.github, self.slack, self.linear, self.jira

    def granted(self, *servers: Tickets) -> dict[str, JsonValue]:
        return {"mcp_servers": [one.server for one in servers]}

    def reach(self, pod: Gateway, key: str) -> tuple[Mapping[str, tuple[str | None, str | None]], tuple[object, ...]]:
        """The login each server is called with over REST and /mcp, and what each of the two lists."""
        rest: Final = McpCaller(pod, key, "rest")
        rpc: Final = McpCaller(pod, key, "mcp")

        def login(server: Tickets) -> str | None:
            calls: Final = tool_calls(server.peer.drain())
            if not calls:
                return _REFUSED
            return _HEADERS.validate_python(calls[0]["headers"])[b"authorization"].decode()

        def both(server: Tickets) -> tuple[str | None, str | None]:
            server.peer.drain()
            rest.call("add", {"a": 2, "b": 3}, server_id=server.server)
            over_rest: Final = login(server)
            rpc.call(f"{server.alias}-add", {"a": 2, "b": 3})
            return over_rest, login(server)

        logins: Final = {one.server: both(one) for one in self.servers()}
        return logins, tuple(tuple(sorted(caller.list_tools().tools)) for caller in (rest, rpc))


@contextmanager
def _fleet(scenario: Scenario) -> Iterator[Fleet]:
    with (
        tickets_server(scenario, "read-only", "ops") as github,
        tickets_server(scenario, "read-only") as slack,
        tickets_server(scenario, "read-only") as linear,
        tickets_server(scenario, "read-only") as jira,
    ):
        granted: Final[list[JsonValue]] = [github.server, slack.server, linear.server]
        yield Fleet(github, slack, linear, jira, scenario.team(object_permission={"mcp_servers": granted}))


@pytest.fixture
def fleet(scenario: Scenario) -> Iterator[Fleet]:
    with _fleet(scenario) as value:
        yield value


def _ok(pod: Gateway, path: str, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    response: Final = pod.request("POST", path, body)
    assert response.status_code == 200, f"{path}: {response.text}"
    return object_value(response.json())


def _set(pod: Gateway, path: str, key: str, fields: Mapping[str, JsonValue], grants: Mapping[str, JsonValue]) -> str:
    """Send only the account map. ``fields`` are what the key was generated with. Returns the key to use now."""
    permission: Final[dict[str, JsonValue]] = {"mcp_auth_profiles": dict(grants)}
    match path:
        case "update":
            _ok(pod, "/key/update", {"key": key, "object_permission": permission})
        case "bulk":
            answer: Final = _ok(pod, "/key/bulk_update", {"keys": [{"key": key, "object_permission": permission}]})
            assert answer["failed_updates"] == [], answer
        case "regenerate":
            return string_value(_ok(pod, "/key/regenerate", {"key": key, "object_permission": permission})["key"])
        case _:
            own: Final = fields.get("object_permission")
            merged: Final[dict[str, JsonValue]] = {**(object_value(own) if own else {}), **permission}
            return string_value(_ok(pod, "/key/generate", {**fields, "object_permission": merged})["key"])
    return key


def _with(logins: Mapping[str, tuple[str | None, str | None]], server: Tickets, account: str) -> Mapping[str, object]:
    before: Final = logins[server.server]
    return {**logins, server.server: tuple(None if one is None else f"Bearer {account}-token" for one in before)}


@pytest.mark.parametrize("path", ("update", "bulk", pytest.param("regenerate", marks=LICENSED), "generate"))
@pytest.mark.parametrize("own", ({}, {"object_permission": {"mcp_servers": []}}), ids=("no-row", "empty-list"))
def test_a_team_key_takes_an_account_and_keeps_its_team_servers(
    pod: Gateway, scenario: Scenario, fleet: Fleet, path: str, own: Mapping[str, JsonValue]
) -> None:
    fields: Final[dict[str, JsonValue]] = {"team_id": fleet.team, **own}
    # Regenerate retires this key, so its cleanup accepts a 404.
    key: Final = string_value(_ok(pod, "/key/generate", fields)["key"])
    scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [key]})
    logins, listed = fleet.reach(pod, key)
    assert [logins[one.server] for one in fleet.servers()] == [(_DEFAULT, _DEFAULT)] * 3 + [(_REFUSED, _REFUSED)]

    now: Final = _set(pod, path, key, fields, {fleet.github.server: "read-only"})
    if now != key:
        scenario.cleanups.callback(pod.request, "POST", "/key/delete", {"keys": [now]})

    assert fleet.reach(pod, now) == (_with(logins, fleet.github, "read-only"), listed)


_KINDS: Final = (
    "no-team",
    "user-grants",
    "team-member",
    "organization",
    "access-group",
    "no-mcp-servers",
    "all-proxy",
    "own-list",
)


def _fields(pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str) -> dict[str, JsonValue]:
    two: Final = fleet.granted(fleet.github, fleet.slack)
    match kind:
        case "user-grants":
            return {"user_id": scenario.user(object_permission=two)}
        case "team-member":
            return {"user_id": scenario.member(fleet.team)}
        case "organization":
            return {"organization_id": scenario.organization(object_permission=two)}
        case "access-group":
            name: Final = f"reach-{uuid.uuid4().hex[:8]}"
            made: Final = pod.request(
                "POST", "/v1/access_group", {"access_group_name": name, "access_mcp_server_ids": two["mcp_servers"]}
            )
            assert made.status_code == 201, made.text
            identity: Final = string_value(object_value(made.json())["access_group_id"])
            scenario.cleanups.callback(pod.request, "DELETE", f"/v1/access_group/{identity}")
            return {"access_group_ids": [identity]}
        case "no-mcp-servers":
            return {"team_id": fleet.team, "object_permission": {"mcp_servers": ["no-mcp-servers"]}}
        case "all-proxy":
            return {"team_id": fleet.team, "object_permission": {"mcp_servers": ["all-proxy-mcpservers"]}}
        case "own-list":
            return {"team_id": fleet.team, "object_permission": two}
        case _:
            return {}


@pytest.mark.parametrize("kind", _KINDS)
def test_setting_only_an_account_never_changes_reach(pod: Gateway, scenario: Scenario, fleet: Fleet, kind: str) -> None:
    fields: Final = _fields(pod, scenario, fleet, kind)
    key: Final = scenario.key(**fields)
    logins, listed = fleet.reach(pod, key)
    before: Final = permission_of(key_holder(key))

    _set(pod, "update", key, fields, {fleet.github.server: "read-only"})

    assert fleet.reach(pod, key) == (_with(logins, fleet.github, "read-only"), listed)
    after: Final = permission_of(key_holder(key))
    assert after is not None
    assert (after["mcp_servers"] or []) == ((before or {}).get("mcp_servers") or [])


def test_an_account_never_opens_a_server(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    logins, listed = fleet.reach(pod, key)
    grants: Final[dict[str, JsonValue]] = {fleet.jira.server: "read-only"}

    _set(pod, "update", key, {}, grants)

    assert fleet.reach(pod, key) == (logins, listed)
    refused: Final = pod.request(
        "POST", "/key/generate", {"team_id": fleet.team, "object_permission": {"mcp_auth_profiles": grants}}
    )
    assert refused.status_code == 400, refused.text


def test_change_and_clear_take_one_request(pod: Gateway, scenario: Scenario, fleet: Fleet) -> None:
    key: Final = scenario.key(team_id=fleet.team)
    logins, listed = fleet.reach(pod, key)
    _set(pod, "update", key, {}, {fleet.github.server: "read-only"})

    _set(pod, "update", key, {}, {fleet.github.server: "ops"})
    assert fleet.reach(pod, key) == (_with(logins, fleet.github, "ops"), listed)

    _set(pod, "update", key, {}, {})
    assert fleet.reach(pod, key) == (logins, listed)
