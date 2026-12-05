"""Human approval gate for risky tool calls (fork addition, see FORK_CHANGES.md).

Ported from SageAI's task-engine approval flow. Server and GUI paths used to
pass ``confirm_callback=lambda _prompt: True`` to ``ToolExecutor``, so every
tool marked ``requires_confirmation`` (``shell_exec``, ``git_commit``,
``agent_kill``) ran without asking when driven from the web UI, the desktop
app or a channel. This module replaces that with a callback that:

1. Queues a ``PendingAction`` in the shared :class:`ApprovalStore`, which the
   frontend's ``ApprovalBell`` already polls via ``/v1/approvals/pending``.
2. Blocks the calling worker thread until the user approves or denies it, or
   until ``timeout_s`` passes. A timeout counts as a denial.

It also adds per-call risk checks (SageAI's ``risk_fn``): a tool can declare a
function of its arguments that says whether *this* call needs approval, so a
read-only ``ls`` doesn't prompt while ``rm -rf`` does. A risk function that
raises is treated as "needs approval" (fail closed). Risk checks only apply to
the approval-store callback; the CLI keeps asking for every call.

Risk functions are looked up in this order:

* ``tool.spec.metadata["risk_fn"]``
* the module-level registry filled by :func:`register_risk_fn`

The gate is on whenever ``security.enforce_tool_confirmation`` is true (the
default). Set it to false to restore the old auto-approve behaviour.
"""

from __future__ import annotations

import logging
import os
import shlex
import threading
import time
from typing import Any, Callable, Dict, Optional

from openjarvis.tools.approval_store import (
    STATUS_APPROVED,
    STATUS_DENIED,
    STATUS_EXECUTED,
    STATUS_EXPIRED,
    STATUS_PENDING,
    TIER_HIGH,
    ApprovalStore,
)

logger = logging.getLogger(__name__)

RISK_SAFE = "safe"
RISK_NEEDS_APPROVAL = "needs_approval"

ACTION_TYPE_TOOL_CALL = "tool_call"

DEFAULT_TIMEOUT_S = 300.0
_TIMEOUT_ENV = "OPENJARVIS_TOOL_APPROVAL_TIMEOUT"

RiskFn = Callable[[Dict[str, Any]], Any]

# ---------------------------------------------------------------------------
# Per-call risk checks
# ---------------------------------------------------------------------------

_RISK_FNS: Dict[str, RiskFn] = {}


def register_risk_fn(tool_name: str, fn: RiskFn) -> None:
    """Register a per-call risk function for *tool_name*.

    *fn* receives the parsed tool arguments and returns ``"safe"`` /
    ``"needs_approval"`` (or a bool, where ``True`` means needs approval).
    """
    _RISK_FNS[tool_name] = fn


def unregister_risk_fn(tool_name: str) -> None:
    _RISK_FNS.pop(tool_name, None)


def _normalize_risk(value: Any) -> str:
    if isinstance(value, bool):
        return RISK_NEEDS_APPROVAL if value else RISK_SAFE
    if isinstance(value, str) and value.strip().lower() in ("safe", "low"):
        return RISK_SAFE
    return RISK_NEEDS_APPROVAL


def assess_risk(tool: Any, params: Dict[str, Any]) -> str:
    """Return ``"safe"`` or ``"needs_approval"`` for one tool call.

    Tools without a risk function need approval whenever they are marked
    ``requires_confirmation``. Errors in a risk function fail closed.
    """
    spec = tool.spec
    fn = (spec.metadata or {}).get("risk_fn") or _RISK_FNS.get(spec.name)
    if fn is None:
        return RISK_NEEDS_APPROVAL
    try:
        return _normalize_risk(fn(dict(params)))
    except Exception:
        logger.warning("risk_fn for %s raised; asking for approval", spec.name)
        return RISK_NEEDS_APPROVAL


def needs_approval(tool: Any, params: Dict[str, Any]) -> bool:
    return assess_risk(tool, params) != RISK_SAFE


# -- shell_exec: read-only commands skip the prompt --------------------------

# Characters that chain, redirect or substitute. Any of them means we can't
# reason about the command from its first word, so ask.
_SHELL_METACHARS = set(";&|<>`$\\\n\r(){}!")

_READ_ONLY_COMMANDS = {
    "pwd",
    "ls",
    "whoami",
    "uname",
    "echo",
    "wc",
    "head",
    "cat",
    "grep",
    "rg",
    "which",
    "du",
    "df",
    "stat",
    "find",
    "git",
}

_FIND_WRITE_FLAGS = {
    "-exec",
    "-execdir",
    "-ok",
    "-okdir",
    "-delete",
    "-fprint",
    "-fprint0",
    "-fprintf",
    "-fls",
}

_GIT_READ_SUBCOMMANDS = {"status", "log", "diff", "show", "rev-parse", "branch"}
_GIT_BRANCH_READ_FLAGS = {"-a", "-v", "-vv", "-r", "--list", "--show-current"}


def shell_exec_risk(params: Dict[str, Any]) -> str:
    """Classify a ``shell_exec`` call. Only simple read-only commands are safe."""
    command = str(params.get("command", "") or "").strip()
    if not command or any(ch in _SHELL_METACHARS for ch in command):
        return RISK_NEEDS_APPROVAL
    if params.get("env_passthrough"):
        return RISK_NEEDS_APPROVAL
    try:
        tokens = shlex.split(command)
    except ValueError:
        return RISK_NEEDS_APPROVAL
    if not tokens:
        return RISK_NEEDS_APPROVAL
    prog, args = tokens[0], tokens[1:]
    # A path ("./ls", "/tmp/ls") could be anything.
    if "/" in prog or prog not in _READ_ONLY_COMMANDS:
        return RISK_NEEDS_APPROVAL
    if prog == "find" and any(a in _FIND_WRITE_FLAGS for a in args):
        return RISK_NEEDS_APPROVAL
    if prog == "rg" and any(a.startswith("--pre") for a in args):
        return RISK_NEEDS_APPROVAL  # --pre runs a preprocessor program
    if prog == "git":
        if not args or args[0].startswith("-"):
            return RISK_NEEDS_APPROVAL  # e.g. git -c core.pager=... log
        sub, rest = args[0], args[1:]
        if sub not in _GIT_READ_SUBCOMMANDS:
            return RISK_NEEDS_APPROVAL
        # --output writes a file; --ext-diff / textconv can run programs.
        if any(
            a.startswith(("--output", "--ext-diff", "--textconv", "--exec"))
            for a in rest
        ):
            return RISK_NEEDS_APPROVAL
        if sub == "branch" and any(a not in _GIT_BRANCH_READ_FLAGS for a in rest):
            return RISK_NEEDS_APPROVAL  # "git branch foo" creates a branch
    return RISK_SAFE


register_risk_fn("shell_exec", shell_exec_risk)


# ---------------------------------------------------------------------------
# Approval callback
# ---------------------------------------------------------------------------


class ToolApprovalCallback:
    """``confirm_callback`` that waits for a human decision in the ApprovalStore.

    Callable as ``cb(prompt) -> bool`` for compatibility with
    ``ToolExecutor``; :func:`request_confirmation` calls :meth:`request`
    instead so the pending action carries the tool name and arguments.
    """

    def __init__(
        self,
        store: Optional[ApprovalStore] = None,
        *,
        timeout_s: Optional[float] = None,
        poll_interval_s: float = 0.5,
        agent_id: str = "",
    ) -> None:
        self._store = store
        self._timeout_s = _resolve_timeout(timeout_s)
        self._poll_interval_s = poll_interval_s
        self._agent_id = agent_id

    @property
    def store(self) -> ApprovalStore:
        if self._store is None:
            self._store = _shared_store()
        return self._store

    def __call__(self, prompt: str) -> bool:
        return self.request("", {}, prompt)

    def request(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        prompt: str,
        *,
        agent_id: str = "",
    ) -> bool:
        agent = agent_id or self._agent_id
        payload: Dict[str, Any] = {"tool": tool_name, "arguments": arguments}
        if agent:
            payload["agent_id"] = agent
        with _store_lock:
            action = self.store.queue_action(
                action_type=ACTION_TYPE_TOOL_CALL,
                description=prompt,
                payload=payload,
                permission_key=f"{ACTION_TYPE_TOOL_CALL}:{tool_name or 'unknown'}",
                tier=TIER_HIGH,
                ttl_hours=max(1, int(self._timeout_s // 3600) + 1),
            )
        logger.info("Waiting for approval of %s (action %s)", tool_name, action.id)

        deadline = time.monotonic() + self._timeout_s
        while True:
            with _store_lock:
                current = self.store.get_action(action.id)
            status = current.status if current else STATUS_DENIED
            if status == STATUS_APPROVED:
                # Mark consumed so ExecuteApprovedActions never re-runs it.
                with _store_lock:
                    self.store.update_status(action.id, STATUS_EXECUTED)
                return True
            if status != STATUS_PENDING:
                return False
            if time.monotonic() >= deadline:
                with _store_lock:
                    self.store.update_status(action.id, STATUS_EXPIRED)
                logger.info("Approval for %s timed out; denying", tool_name)
                return False
            time.sleep(self._poll_interval_s)


def confirm_tool_call(
    callback: Callable[[str], bool],
    tool: Any,
    params: Dict[str, Any],
    prompt: str,
    *,
    agent_id: str = "",
) -> bool:
    """Entry point used by ``ToolExecutor`` for ``requires_confirmation`` tools.

    Per-call risk checks only apply to the approval-store callback used by the
    server and GUI. Other callbacks (the CLI's TTY prompt, tests, custom code)
    are asked every time, exactly as upstream does.
    """
    if isinstance(callback, ToolApprovalCallback) and not needs_approval(tool, params):
        return True
    return request_confirmation(
        callback, tool.spec.name, params, prompt, agent_id=agent_id
    )


def request_confirmation(
    callback: Callable[[str], bool],
    tool_name: str,
    params: Dict[str, Any],
    prompt: str,
    *,
    agent_id: str = "",
) -> bool:
    """Ask *callback* to confirm a tool call, passing tool details if it can."""
    if isinstance(callback, ToolApprovalCallback):
        return callback.request(tool_name, params, prompt, agent_id=agent_id)
    return bool(callback(prompt))


def make_approval_callback(
    store: Optional[ApprovalStore] = None,
    timeout_s: Optional[float] = None,
    *,
    agent_id: str = "",
    poll_interval_s: float = 0.5,
) -> ToolApprovalCallback:
    return ToolApprovalCallback(
        store, timeout_s=timeout_s, poll_interval_s=poll_interval_s, agent_id=agent_id
    )


def _always_yes(_prompt: str) -> bool:
    return True


def server_confirm_callback(app_state: Any = None, agent_id: str = "") -> Callable:
    """Confirm callback for server/GUI paths.

    Asks through the ApprovalStore unless ``security.enforce_tool_confirmation``
    is explicitly false in the loaded config.
    """
    config = getattr(app_state, "config", None) if app_state is not None else None
    security = getattr(config, "security", None)
    if security is not None and not getattr(
        security, "enforce_tool_confirmation", True
    ):
        return _always_yes
    return make_approval_callback(agent_id=agent_id)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

_store_lock = threading.Lock()
_shared: Optional[ApprovalStore] = None


def _shared_store() -> ApprovalStore:
    # Same default DB file as server/approval_routes.py; WAL keeps it safe.
    global _shared
    with _store_lock:
        if _shared is None:
            _shared = ApprovalStore()
        return _shared


def _resolve_timeout(timeout_s: Optional[float]) -> float:
    if timeout_s is not None:
        return float(timeout_s)
    raw = os.environ.get(_TIMEOUT_ENV, "")
    try:
        return float(raw) if raw else DEFAULT_TIMEOUT_S
    except ValueError:
        return DEFAULT_TIMEOUT_S


__all__ = [
    "ACTION_TYPE_TOOL_CALL",
    "DEFAULT_TIMEOUT_S",
    "RISK_NEEDS_APPROVAL",
    "RISK_SAFE",
    "ToolApprovalCallback",
    "assess_risk",
    "confirm_tool_call",
    "make_approval_callback",
    "needs_approval",
    "register_risk_fn",
    "request_confirmation",
    "server_confirm_callback",
    "shell_exec_risk",
    "unregister_risk_fn",
]
