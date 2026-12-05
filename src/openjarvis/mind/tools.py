"""Agent tools for the fork's mind features (registered via tools/fork_tools)."""

from __future__ import annotations

import json
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec


def _fail(name: str, msg: str) -> ToolResult:
    return ToolResult(tool_name=name, content=msg, success=False)


@ToolRegistry.register("nightshift")
class NightshiftTool(BaseTool):
    """Review and consolidate Hindsight episodes into standing directives."""

    tool_id = "nightshift"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="nightshift",
            description=(
                "Memory consolidation. action=review lists chat episodes waiting"
                " to be consolidated and the current standing directives."
                " action=commit stores one new standing directive distilled from"
                " those episodes (a short rule for helping this user better),"
                " optionally a rolling summary, and retires the episodes."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["review", "commit"]},
                    "directive": {
                        "type": "string",
                        "description": "One standing directive, under 300 chars.",
                    },
                    "episode_ids": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "Ids of the episodes the directive covers.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Optional updated rolling summary.",
                    },
                },
                "required": ["action"],
            },
            category="memory",
            required_capabilities=["memory:write"],
        )

    def execute(self, **params: Any) -> ToolResult:
        from openjarvis.memory.hindsight import get_configured_store
        from openjarvis.mind import nightshift
        from openjarvis.mind.paths import memory_md_path

        store = get_configured_store()
        if store is None:
            return _fail(
                "nightshift", 'Nightshift needs [memory] backend = "hindsight".'
            )
        action = params.get("action", "review")
        if action == "review":
            data = nightshift.review(store)
            return ToolResult(
                tool_name="nightshift", content=json.dumps(data, indent=2)
            )
        if action == "commit":
            data = nightshift.commit(
                store,
                str(params.get("directive", "") or ""),
                params.get("episode_ids") or [],
                summary=str(params.get("summary", "") or ""),
                memory_path=memory_md_path(),
            )
            return ToolResult(tool_name="nightshift", content=json.dumps(data))
        return _fail("nightshift", f"Unknown action: {action}")


@ToolRegistry.register("tempo_status")
class TempoStatusTool(BaseTool):
    """Report Tempo's current mode (Focus, Calm or Rest) and why."""

    tool_id = "tempo_status"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="tempo_status",
            description="Current assistant mode (focus, calm or rest) and why.",
            parameters={"type": "object", "properties": {}},
            category="system",
        )

    def execute(self, **params: Any) -> ToolResult:
        from openjarvis.mind.tempo import get_tempo

        return ToolResult(
            tool_name="tempo_status", content=json.dumps(get_tempo().snapshot())
        )


_TOOLS = {"nightshift": NightshiftTool, "tempo_status": TempoStatusTool}


def ensure_registered() -> None:
    for key, cls in _TOOLS.items():
        if not ToolRegistry.contains(key):
            ToolRegistry.register_value(key, cls)
