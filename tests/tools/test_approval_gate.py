"""Tests for the fork's human approval gate (tools/approval_gate.py)."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from openjarvis.core.types import ToolCall, ToolResult
from openjarvis.tools import approval_gate as gate
from openjarvis.tools._stubs import BaseTool, ToolExecutor, ToolSpec
from openjarvis.tools.approval_store import (
    STATUS_APPROVED,
    STATUS_DENIED,
    STATUS_EXECUTED,
    STATUS_EXPIRED,
    ApprovalStore,
)


class _RiskyTool(BaseTool):
    tool_id = "risky"

    def __init__(self, metadata: dict | None = None) -> None:
        self.calls: list[dict] = []
        self._metadata = metadata or {}

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="risky",
            description="does something risky",
            parameters={"type": "object", "properties": {}},
            requires_confirmation=True,
            metadata=self._metadata,
        )

    def execute(self, **params: Any) -> ToolResult:
        self.calls.append(params)
        return ToolResult(tool_name="risky", content="ran", success=True)


@pytest.fixture
def store(tmp_path) -> ApprovalStore:
    s = ApprovalStore(str(tmp_path / "approvals.db"))
    yield s
    s.close()


def _decide_when_pending(store: ApprovalStore, status: str) -> threading.Thread:
    """Approve/deny the first pending action from another thread.

    Uses its own connection to the same DB, as the HTTP routes do.
    """

    def worker() -> None:
        ui_store = ApprovalStore(store._db_path)
        try:
            for _ in range(200):
                pending = ui_store.list_pending()
                if pending:
                    ui_store.update_status(pending[0].id, status)
                    return
                time.sleep(0.01)
        finally:
            ui_store.close()

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return t


def _executor(tool: BaseTool, callback: Any) -> ToolExecutor:
    return ToolExecutor(
        [tool], interactive=True, confirm_callback=callback, agent_id="agent-1"
    )


def _call(args: dict | None = None) -> ToolCall:
    return ToolCall(id="c1", name="risky", arguments=json.dumps(args or {"x": 1}))


# -- callback ---------------------------------------------------------------


def test_approved_call_runs_and_is_marked_consumed(store):
    tool = _RiskyTool()
    cb = gate.make_approval_callback(store, timeout_s=5, poll_interval_s=0.01)
    t = _decide_when_pending(store, STATUS_APPROVED)

    result = _executor(tool, cb).execute(_call())
    t.join(timeout=5)

    assert result.success and result.content == "ran"
    assert tool.calls == [{"x": 1}]
    rows = store._conn.execute(
        "SELECT action_type, status, payload FROM pending_actions"
    ).fetchall()
    assert len(rows) == 1
    action_type, status, payload = rows[0]
    assert action_type == gate.ACTION_TYPE_TOOL_CALL
    # Consumed, so ExecuteApprovedActions never re-runs it.
    assert status == STATUS_EXECUTED
    assert store.list_approved() == []
    assert json.loads(payload) == {
        "tool": "risky",
        "arguments": {"x": 1},
        "agent_id": "agent-1",
    }


def test_denied_call_does_not_run(store):
    tool = _RiskyTool()
    cb = gate.make_approval_callback(store, timeout_s=5, poll_interval_s=0.01)
    t = _decide_when_pending(store, STATUS_DENIED)

    result = _executor(tool, cb).execute(_call())
    t.join(timeout=5)

    assert not result.success
    assert "denied" in result.content
    assert tool.calls == []


def test_timeout_counts_as_denial(store):
    tool = _RiskyTool()
    cb = gate.make_approval_callback(store, timeout_s=0.05, poll_interval_s=0.01)

    result = _executor(tool, cb).execute(_call())

    assert not result.success
    assert tool.calls == []
    (status,) = store._conn.execute("SELECT status FROM pending_actions").fetchone()
    assert status == STATUS_EXPIRED
    assert store.list_pending() == []


def test_timeout_from_env(monkeypatch):
    monkeypatch.setenv("OPENJARVIS_TOOL_APPROVAL_TIMEOUT", "12")
    assert gate.make_approval_callback()._timeout_s == 12.0
    monkeypatch.setenv("OPENJARVIS_TOOL_APPROVAL_TIMEOUT", "nope")
    assert gate.make_approval_callback()._timeout_s == gate.DEFAULT_TIMEOUT_S


def test_plain_callable_still_supported():
    tool = _RiskyTool()
    prompts: list[str] = []

    def cb(prompt: str) -> bool:
        prompts.append(prompt)
        return False

    result = _executor(tool, cb).execute(_call())
    assert not result.success
    assert prompts and "risky" in prompts[0]


def test_no_callback_still_refuses_even_if_risk_is_safe():
    tool = _RiskyTool(metadata={"risk_fn": lambda _p: "safe"})
    result = ToolExecutor([tool]).execute(_call())
    assert not result.success
    assert "no confirmation callback" in result.content
    assert tool.calls == []


# -- per-call risk ----------------------------------------------------------


def test_risk_check_skips_the_prompt(store):
    tool = _RiskyTool(metadata={"risk_fn": lambda p: "safe" if p["x"] == 1 else "x"})
    cb = gate.make_approval_callback(store, timeout_s=0.05, poll_interval_s=0.01)

    result = _executor(tool, cb).execute(_call({"x": 1}))

    assert result.success
    assert store._conn.execute("SELECT COUNT(*) FROM pending_actions").fetchone() == (
        0,
    )
    # Same tool, risky arguments: asks, times out, denies.
    result = _executor(tool, cb).execute(_call({"x": 2}))
    assert not result.success
    assert tool.calls == [{"x": 1}]


def test_risk_fn_error_fails_closed():
    def boom(_p):
        raise RuntimeError("bad")

    tool = _RiskyTool(metadata={"risk_fn": boom})
    assert gate.assess_risk(tool, {}) == gate.RISK_NEEDS_APPROVAL


def test_plain_callbacks_are_asked_even_when_risk_is_safe():
    # CLI TTY prompts keep upstream's "always ask" behaviour.
    tool = _RiskyTool(metadata={"risk_fn": lambda _p: "safe"})
    asked: list[str] = []
    result = _executor(tool, lambda p: asked.append(p) or True).execute(_call())
    assert result.success
    assert len(asked) == 1


def test_registered_risk_fn_and_bool_results():
    tool = _RiskyTool()
    gate.register_risk_fn("risky", lambda _p: False)  # False = no approval needed
    try:
        assert gate.assess_risk(tool, {}) == gate.RISK_SAFE
        gate.register_risk_fn("risky", lambda _p: True)
        assert gate.assess_risk(tool, {}) == gate.RISK_NEEDS_APPROVAL
    finally:
        gate.unregister_risk_fn("risky")
    assert gate.assess_risk(tool, {}) == gate.RISK_NEEDS_APPROVAL


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "pwd",
        "cat README.md",
        "grep -rn foo src",
        "find . -name '*.py'",
        "git status",
        "git log --oneline -5",
        "git diff HEAD~1",
        "git branch -a",
    ],
)
def test_shell_read_only_commands_are_safe(command):
    assert gate.shell_exec_risk({"command": command}) == gate.RISK_SAFE


@pytest.mark.parametrize(
    "command",
    [
        "",
        "rm -rf /",
        "ls; rm -rf /",
        "ls && rm x",
        "cat a | sh",
        "echo hi > file",
        "echo $(whoami)",
        "echo `id`",
        "./ls",
        "/bin/ls",
        "find . -delete",
        "find . -exec rm {} ;",
        "rg --pre ./evil foo",
        "git commit -m x",
        "git push",
        "git branch new-branch",
        "git -c core.pager=sh log",
        "git diff --output=/tmp/x",
        "python -c 'print(1)'",
        "ls 'unterminated",
    ],
)
def test_shell_risky_commands_need_approval(command):
    assert gate.shell_exec_risk({"command": command}) == gate.RISK_NEEDS_APPROVAL


def test_shell_env_passthrough_needs_approval():
    params = {"command": "ls", "env_passthrough": ["AWS_SECRET_ACCESS_KEY"]}
    assert gate.shell_exec_risk(params) == gate.RISK_NEEDS_APPROVAL


def test_shell_exec_tool_uses_registered_risk_fn():
    from openjarvis.tools.shell_exec import ShellExecTool

    tool = ShellExecTool()
    assert not gate.needs_approval(tool, {"command": "ls"})
    assert gate.needs_approval(tool, {"command": "rm -rf ~"})


# -- server wiring ----------------------------------------------------------


def test_server_callback_asks_by_default():
    cb = gate.server_confirm_callback(None, "a1")
    assert isinstance(cb, gate.ToolApprovalCallback)
    state = SimpleNamespace(config=SimpleNamespace(security=SimpleNamespace()))
    assert isinstance(gate.server_confirm_callback(state), gate.ToolApprovalCallback)


def test_server_callback_respects_enforce_flag_off():
    state = SimpleNamespace(
        config=SimpleNamespace(
            security=SimpleNamespace(enforce_tool_confirmation=False)
        )
    )
    cb = gate.server_confirm_callback(state, "a1")
    assert not isinstance(cb, gate.ToolApprovalCallback)
    assert cb("anything") is True


def test_agent_manager_routes_have_no_always_yes_callbacks():
    from pathlib import Path

    import openjarvis.server.agent_manager_routes as routes

    src = Path(routes.__file__).read_text(encoding="utf-8")
    assert "confirm_callback=lambda _prompt: True" not in src
    assert src.count("server_confirm_callback(") >= 4
