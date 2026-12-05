"""Agent tools for Wayfinder and Pricewatch (registered via tools/fork_tools)."""

from __future__ import annotations

import json
from typing import Any

from openjarvis.core.registry import ToolRegistry
from openjarvis.core.types import ToolResult
from openjarvis.tools._stubs import BaseTool, ToolSpec


def _fail(name: str, msg: str) -> ToolResult:
    return ToolResult(tool_name=name, content=msg, success=False)


@ToolRegistry.register("lookup_airport")
class LookupAirportTool(BaseTool):
    """Resolve a city or airport name to IATA codes."""

    tool_id = "lookup_airport"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="lookup_airport",
            description=(
                "Find the 3-letter IATA airport code for a city, airport name"
                " or country (built-in index of major hubs)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "City, airport name or code, e.g. 'Tokyo'.",
                    }
                },
                "required": ["query"],
            },
            category="travel",
        )

    def execute(self, **params: Any) -> ToolResult:
        from openjarvis.travel.wayfinder import lookup_airports

        query = str(params.get("query", "")).strip()
        matches = lookup_airports(query)
        if not matches:
            return ToolResult(
                tool_name="lookup_airport",
                content=(
                    f"No airport in the built-in index matches {query!r}. Any"
                    " valid 3-letter IATA code still works with search_flights."
                ),
            )
        lines = [
            f"{m['code']}: {m['name']} ({m['city']}, {m['country']})" for m in matches
        ]
        return ToolResult(tool_name="lookup_airport", content="\n".join(lines))


@ToolRegistry.register("search_flights")
class SearchFlightsTool(BaseTool):
    """Wayfinder flight search: booking links always, live fares when keyed."""

    tool_id = "search_flights"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="search_flights",
            description=(
                "Search flights for a route. Returns pre-filled Google Flights,"
                " Kayak and Skyscanner links, plus live fares when an Amadeus,"
                " SerpApi or Duffel key is configured. Read-only: never books."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "origin": {
                        "type": "string",
                        "description": "Origin city or IATA code.",
                    },
                    "destination": {
                        "type": "string",
                        "description": "Destination city or IATA code.",
                    },
                    "depart_date": {
                        "type": "string",
                        "description": "YYYY-MM-DD (default: 30 days out).",
                    },
                    "return_date": {
                        "type": "string",
                        "description": "YYYY-MM-DD for a round trip.",
                    },
                    "passengers": {"type": "integer", "minimum": 1, "maximum": 9},
                    "cabin": {
                        "type": "string",
                        "enum": ["ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST"],
                    },
                    "max_price": {"type": "number"},
                },
                "required": ["origin", "destination"],
            },
            category="travel",
            timeout_seconds=40.0,
            required_capabilities=["network:fetch"],
        )

    def execute(self, **params: Any) -> ToolResult:
        from openjarvis.travel.wayfinder import format_search, search_flights

        try:
            res = search_flights(
                str(params.get("origin", "")),
                str(params.get("destination", "")),
                str(params.get("depart_date", "") or ""),
                str(params.get("return_date", "") or ""),
                int(params.get("passengers") or 1),
                str(params.get("cabin") or "ECONOMY"),
                params.get("max_price"),
            )
        except ValueError as exc:
            return _fail("search_flights", str(exc))
        return ToolResult(
            tool_name="search_flights",
            content=format_search(res),
            metadata={"provider": res["provider"], "offers": len(res["offers"])},
        )


@ToolRegistry.register("pricewatch")
class PricewatchTool(BaseTool):
    """Track product pages and flight routes against a target price."""

    tool_id = "pricewatch"

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name="pricewatch",
            description=(
                "Price watches. action=add creates a watch on a product page"
                " (kind=product, url) or a flight route (kind=flight, origin,"
                " destination, depart_date) with an optional target_price."
                " action=list shows watches with last and lowest prices."
                " action=check fetches current prices now (one id or all) and"
                " flags drops to the target. action=history shows past prices."
                " action=remove deletes a watch."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["add", "list", "check", "history", "remove"],
                    },
                    "id": {"type": "integer", "description": "Watch id."},
                    "kind": {"type": "string", "enum": ["product", "flight"]},
                    "name": {"type": "string"},
                    "url": {"type": "string"},
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "depart_date": {"type": "string"},
                    "return_date": {"type": "string"},
                    "target_price": {"type": "number"},
                    "currency": {"type": "string"},
                },
                "required": ["action"],
            },
            category="travel",
            timeout_seconds=120.0,
            required_capabilities=["network:fetch"],
        )

    def execute(self, **params: Any) -> ToolResult:
        from openjarvis.travel.pricewatch import get_store

        store = get_store()
        action = params.get("action", "list")
        watch_id = params.get("id")
        try:
            if action == "add":
                kind = str(params.get("kind", "")).lower()
                spec = {
                    k: params.get(k)
                    for k in (
                        "url",
                        "origin",
                        "destination",
                        "depart_date",
                        "return_date",
                    )
                    if params.get(k)
                }
                new_id = store.add(
                    kind,
                    str(params.get("name", "")),
                    spec,
                    params.get("target_price"),
                    str(params.get("currency") or "USD"),
                )
                watch = store.get(new_id)
                target = watch["target_price"]
                return ToolResult(
                    tool_name="pricewatch",
                    content=(
                        f"Watch #{new_id} added: {watch['name']} ({kind})"
                        + (f", alert at or under {target:g}." if target else ".")
                    ),
                    metadata={"id": new_id},
                )
            if action == "list":
                watches = store.list()
                if not watches:
                    return ToolResult(tool_name="pricewatch", content="No watches.")
                return ToolResult(
                    tool_name="pricewatch",
                    content=json.dumps(watches, indent=2, default=str),
                )
            if action == "check":
                results = store.check(int(watch_id) if watch_id else None)
                if not results:
                    return ToolResult(
                        tool_name="pricewatch", content="No active watches to check."
                    )
                return ToolResult(
                    tool_name="pricewatch",
                    content=json.dumps(results, indent=2),
                    metadata={"alerts": sum(1 for r in results if r["alert"])},
                )
            if action == "history":
                if not watch_id:
                    return _fail("pricewatch", "history needs an id")
                return ToolResult(
                    tool_name="pricewatch",
                    content=json.dumps(store.history(int(watch_id)), indent=2),
                )
            if action == "remove":
                if not watch_id:
                    return _fail("pricewatch", "remove needs an id")
                ok = store.remove(int(watch_id))
                return ToolResult(
                    tool_name="pricewatch",
                    content=f"Watch #{watch_id} removed."
                    if ok
                    else f"No watch #{watch_id}.",
                    success=ok,
                )
        except ValueError as exc:
            return _fail("pricewatch", str(exc))
        return _fail("pricewatch", f"Unknown action {action!r}")


_TOOLS = {
    "lookup_airport": LookupAirportTool,
    "search_flights": SearchFlightsTool,
    "pricewatch": PricewatchTool,
}


def ensure_registered() -> None:
    for key, cls in _TOOLS.items():
        if not ToolRegistry.contains(key):
            ToolRegistry.register_value(key, cls)
