"""Bus events for the fork's mind features (Mindscope shows them live).

Each feature calls :func:`publish` with a short kind (``council``,
``recall``, ``nightshift``, ``tempo``, ``compass``). The event is published
as ``EventType("mind_<kind>")`` when that member exists in
``core/events.py``, and silently skipped otherwise, so features never depend
on the event types being present.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict

logger = logging.getLogger(__name__)


def publish(bus: Any, kind: str, data: Dict[str, Any]) -> bool:
    if bus is None:
        return False
    try:
        from openjarvis.core.events import EventType

        event_type = EventType(f"mind_{kind}")
    except ValueError:
        return False
    try:
        bus.publish(event_type, {"kind": kind, "ts": time.time(), **data})
        return True
    except Exception:
        logger.debug("Mind event %s failed", kind, exc_info=True)
        return False


__all__ = ["publish"]
