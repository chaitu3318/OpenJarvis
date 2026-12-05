"""End-to-end: a gated tool call shows up in /v1/approvals and the UI decides it."""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import pytest

from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.tools import approval_gate as gate
from openjarvis.tools._stubs import BaseTool, ToolExecutor, ToolSpec
from openjarvis.tools.approval_store import ApprovalStore

fastapi = pytest.importorskip("fastapi")
from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


class _Shell(BaseTool):
    tool_id = "fake_shell"

    def __init__(self) -> None:
        self.ran = False

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="fake_shell",
            description="",
            parameters={"type": "object", "properties": {}},
            requires_confirmation=True,
        )

    def execute(self, **params: Any) -> ToolResult:
        self.ran = True
        return ToolResult(tool_name="fake_shell", content="ok", success=True)


@pytest.fixture
def setup(tmp_path):
    import openjarvis.server.approval_routes as ar

    store = ApprovalStore(db_path=str(tmp_path / "approvals.db"))
    original = ar._store
    ar._store = store
    app = FastAPI()
    app.include_router(ar.router)
    yield store, TestClient(app)
    ar._store = original
    store.close()


def _run_in_thread(executor: ToolExecutor, out: dict) -> threading.Thread:
    def worker() -> None:
        out["result"] = executor.execute(
            ToolCall(id="1", name="fake_shell", arguments=json.dumps({"cmd": "x"}))
        )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return t


def _wait_for_pending(client: TestClient) -> dict:
    for _ in range(200):
        body = client.get("/v1/approvals/pending").json()
        if body["count"]:
            return body["actions"][0]
        time.sleep(0.01)
    raise AssertionError("gated call never appeared in /v1/approvals/pending")


@pytest.mark.parametrize("decision,should_run", [("approve", True), ("deny", False)])
def test_ui_decision_unblocks_tool_call(setup, decision, should_run):
    store, client = setup
    tool = _Shell()
    # Separate connection to the same DB, as in production.
    agent_store = ApprovalStore(db_path=store._db_path)
    cb = gate.make_approval_callback(agent_store, timeout_s=5, poll_interval_s=0.01)
    executor = ToolExecutor(
        [tool], interactive=True, confirm_callback=cb, agent_id="agent-9"
    )
    out: dict = {}
    t = _run_in_thread(executor, out)

    action = _wait_for_pending(client)
    assert action["action_type"] == "tool_call"
    assert action["payload"]["tool"] == "fake_shell"
    assert action["payload"]["agent_id"] == "agent-9"

    assert client.post(f"/v1/approvals/{action['id']}/{decision}").status_code == 200
    t.join(timeout=5)

    assert out["result"].success is should_run
    assert tool.ran is should_run
    assert client.get("/v1/approvals/pending").json()["count"] == 0
    agent_store.close()
