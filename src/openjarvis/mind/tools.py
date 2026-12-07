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


@ToolRegistry.register("compass")
class CompassTool(BaseTool):
    """Read and update the assistant's self-model and open goals."""

    tool_id = "compass"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="compass",
            description=(
                "The assistant's self-model (Compass). Actions: status (state,"
                " narrative, open goals); add_goal (text, priority: critical,"
                " active or background); next_goal (the goal to reflect on now);"
                " reflect (goal_id, conclusion, resolved); close_goal (goal_id,"
                " status: resolved or dropped, note); set_state (coherence:"
                " clear, strained or conflicted; tension: low, medium or high);"
                " add_insight (insight: one thing learned about helping the user)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "status",
                            "add_goal",
                            "next_goal",
                            "reflect",
                            "close_goal",
                            "set_state",
                            "add_insight",
                        ],
                    },
                    "text": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["critical", "active", "background"],
                    },
                    "goal_id": {"type": "integer"},
                    "conclusion": {"type": "string"},
                    "resolved": {"type": "boolean"},
                    "status": {"type": "string", "enum": ["resolved", "dropped"]},
                    "note": {"type": "string"},
                    "coherence": {
                        "type": "string",
                        "enum": ["clear", "strained", "conflicted"],
                    },
                    "tension": {"type": "string", "enum": ["low", "medium", "high"]},
                    "insight": {"type": "string"},
                },
                "required": ["action"],
            },
            category="memory",
            required_capabilities=["memory:write"],
        )

    def execute(self, **params: Any) -> ToolResult:
        from openjarvis.mind.compass import get_compass

        compass = get_compass()
        if compass is None:
            return _fail("compass", "Compass is off for this persona.")
        action = params.get("action", "status")
        try:
            if action == "status":
                data: Any = compass.snapshot()
            elif action == "add_goal":
                data = compass.add_goal(
                    str(params.get("text", "")), params.get("priority") or "active"
                ).to_dict()
            elif action == "next_goal":
                goal = compass.next_goal_to_reflect()
                data = goal.to_dict() if goal else {"goal": None}
            elif action == "reflect":
                goal = compass.reflect(
                    int(params["goal_id"]),
                    str(params.get("conclusion", "")),
                    resolved=bool(params.get("resolved", False)),
                )
                _remember_reflection(goal.id, goal.text, goal.note)
                data = goal.to_dict()
            elif action == "close_goal":
                data = {
                    "closed": compass.close_goal(
                        int(params["goal_id"]),
                        params.get("status") or "resolved",
                        str(params.get("note", "")),
                    )
                }
            elif action == "set_state":
                data = compass.set_state(
                    coherence=params.get("coherence"), tension=params.get("tension")
                )
            elif action == "add_insight":
                data = {"stored": compass.add_insight(str(params.get("insight", "")))}
            else:
                return _fail("compass", f"Unknown action: {action}")
        except (KeyError, ValueError) as exc:
            return _fail("compass", f"compass {action} failed: {exc}")
        return ToolResult(tool_name="compass", content=json.dumps(data))


def _remember_reflection(goal_id: int, goal_text: str, conclusion: str) -> None:
    """Keep Daydream's conclusions in Hindsight so Nightshift can learn from them."""
    if not conclusion:
        return
    try:
        from openjarvis.memory.hindsight import KIND_EPISODE, get_configured_store

        store = get_configured_store()
        if store is not None:
            store.remember(
                f"Reflection on goal #{goal_id} ({goal_text}): {conclusion}",
                kind=KIND_EPISODE,
                source="daydream",
                importance=0.5,
            )
    except Exception:
        pass


_TOOLS = {
    "nightshift": NightshiftTool,
    "tempo_status": TempoStatusTool,
    "compass": CompassTool,
}


def ensure_registered() -> None:
    for key, cls in _TOOLS.items():
        if not ToolRegistry.contains(key):
            ToolRegistry.register_value(key, cls)
