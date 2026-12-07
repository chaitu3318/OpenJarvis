"""Mindscope: a live view of the assistant's thinking (fork addition).

``GET /v1/mindscope`` returns one snapshot for the dashboard panel:

* ``tempo``: current mode (focus, calm, rest) and why.
* ``compass``: coherence, tension, narrative and open goals, if Compass is
  in use for the active persona.
* ``memory``: Hindsight counts and the most important recent memories, if
  ``[memory] backend = "hindsight"``. Untrusted memories are counted but
  their text is never returned.
* ``events``: the latest mind events (recall, council stages, nightshift
  runs, mode changes, goal changes), newest first.
* ``graph``: up to 60 concept nodes and their edges from the knowledge graph,
  if the user keeps one.

The same events are also forwarded on ``/v1/agents/events`` (WebSocket).
"""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from fastapi import APIRouter, Query
except ImportError:  # pragma: no cover
    raise ImportError("fastapi is required for mindscope routes")

logger = logging.getLogger(__name__)

router = APIRouter()

GRAPH_LIMIT = 60
MEMORY_LIMIT = 12


def _tempo() -> Dict[str, Any]:
    from openjarvis.mind.tempo import get_tempo

    return get_tempo().snapshot()


def _compass() -> Optional[Dict[str, Any]]:
    from openjarvis.mind.compass import get_compass

    compass = get_compass(create=False)
    return compass.snapshot() if compass else None


def _memory() -> Optional[Dict[str, Any]]:
    from openjarvis.memory.hindsight import get_configured_store

    store = get_configured_store()
    if store is None:
        return None
    memories = store.memories()
    trusted = [m for m in memories if m.trusted_for_recall]
    top = sorted(
        trusted, key=lambda m: (m.pinned, m.importance, m.last_access), reverse=True
    )[:MEMORY_LIMIT]
    return {
        **store.stats(),
        "untrusted": len(memories) - len(trusted),
        "top": [
            {
                "id": m.id,
                "kind": m.kind,
                "text": m.text[:240],
                "importance": round(m.importance, 2),
                "pinned": m.pinned,
                "access_count": m.access_count,
            }
            for m in top
        ],
    }


def _graph(db_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    from openjarvis.core.config import DEFAULT_CONFIG_DIR

    path = db_path or (DEFAULT_CONFIG_DIR / "knowledge_graph.db")
    if not Path(path).exists():
        return None
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        nodes = conn.execute(
            "SELECT entity_id, entity_type, name FROM entities "
            "ORDER BY created_at DESC LIMIT ?",
            (GRAPH_LIMIT,),
        ).fetchall()
        ids = {n[0] for n in nodes}
        edges = [
            r
            for r in conn.execute(
                "SELECT source_id, target_id, relation_type FROM relations "
                "ORDER BY created_at DESC LIMIT ?",
                (GRAPH_LIMIT * 3,),
            ).fetchall()
            if r[0] in ids and r[1] in ids
        ]
    except sqlite3.Error:
        return None
    finally:
        conn.close()
    return {
        "nodes": [{"id": n[0], "type": n[1], "name": n[2]} for n in nodes],
        "edges": [{"source": e[0], "target": e[1], "relation": e[2]} for e in edges],
    }


def _safe(fn: Any) -> Any:
    try:
        return fn()
    except Exception:
        logger.debug("Mindscope section %s failed", fn.__name__, exc_info=True)
        return None


@router.get("/v1/mindscope")
async def mindscope_snapshot(
    limit: int = Query(50, ge=1, le=200),
) -> Dict[str, Any]:
    from openjarvis.mind.events import recent

    return {
        "tempo": _safe(_tempo),
        "compass": _safe(_compass),
        "memory": _safe(_memory),
        "graph": _safe(_graph),
        "events": recent(limit),
    }


__all__ = ["router"]
