"""Bus events for the fork's mind features (Mindscope shows them live).

Each feature calls :func:`publish` with a short kind (``council``,
``recall``, ``nightshift``, ``tempo``, ``compass``). The event goes on the
given bus (or the process-wide bus) as ``EventType("mind_<kind>")``, and is
also kept in a small in-memory ring buffer that ``/v1/mindscope`` serves, so
the panel works even without a WebSocket connection.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional

logger = logging.getLogger(__name__)

KINDS = ("recall", "council", "nightshift", "tempo", "compass")
MAX_RECENT = 200

_recent: Deque[Dict[str, Any]] = collections.deque(maxlen=MAX_RECENT)
_recent_lock = threading.Lock()


def publish(bus: Any, kind: str, data: Dict[str, Any]) -> bool:
    """Record and publish a mind event. Never raises."""
    event = {"kind": kind, "ts": time.time(), **data}
    with _recent_lock:
        _recent.append(event)
    try:
        from openjarvis.core.events import EventType, get_event_bus

        event_type = EventType(f"mind_{kind}")
        (bus or get_event_bus()).publish(event_type, event)
        return True
    except Exception:
        logger.debug("Mind event %s not published", kind, exc_info=True)
        return False


def recent(limit: int = 100, kind: Optional[str] = None) -> List[Dict[str, Any]]:
    """Newest-first recent mind events."""
    with _recent_lock:
        items = list(_recent)
    if kind:
        items = [e for e in items if e.get("kind") == kind]
    return list(reversed(items))[: max(0, limit)]


def clear() -> None:
    with _recent_lock:
        _recent.clear()


__all__ = ["KINDS", "clear", "publish", "recent"]
