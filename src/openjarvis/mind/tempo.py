"""Tempo: the assistant's mode regulator (fork addition, see FORK_CHANGES.md).

Ported from SageAI's ``core/triguna_regulator.py``. Tempo picks one of three
modes from a few signals and uses it to decide when background operators may
run, so reflection and consolidation never compete with a live conversation:

* **Focus**: the user talked to the assistant within the focus window
  (default 5 minutes), or a critical goal is open. Background thinking waits.
* **Rest**: the user is away and there is consolidation work, meaning enough
  unconsolidated episodes have piled up (default 5) or the self-model reports
  a conflict. Nightshift may run.
* **Calm**: the user is away and there is nothing to consolidate. Daydream
  may reflect on open goals.

Operators listed in :data:`OPERATOR_MODES` only run in their modes; the
scheduler defers them by :data:`DEFER_SECONDS` otherwise. Other operators are
never gated.

Signals are pluggable (:meth:`Tempo.register_signal`), so later features add
their own. Built in: ``episodes_pending`` (Hindsight) and ``conflicted``
(Compass). A ``critical_goal`` signal is supported but not registered by
default, because it would block Daydream from ever reflecting on that goal.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


class Mode(str, Enum):
    FOCUS = "focus"
    CALM = "calm"
    REST = "rest"


OPERATOR_MODES: Dict[str, frozenset] = {
    "nightshift": frozenset({Mode.REST}),
    "daydream": frozenset({Mode.CALM}),
}

DEFER_SECONDS = 60.0
DEFAULT_FOCUS_WINDOW_S = 300.0
DEFAULT_REST_THRESHOLD = 5

Signal = Callable[[], Any]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


class Tempo:
    """Compute the current :class:`Mode` and gate background operators."""

    def __init__(
        self,
        *,
        focus_window_s: Optional[float] = None,
        rest_threshold: Optional[int] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.focus_window_s = (
            focus_window_s
            if focus_window_s is not None
            else _env_float("OPENJARVIS_TEMPO_FOCUS_WINDOW", DEFAULT_FOCUS_WINDOW_S)
        )
        self.rest_threshold = (
            rest_threshold
            if rest_threshold is not None
            else int(
                _env_float("OPENJARVIS_TEMPO_REST_THRESHOLD", DEFAULT_REST_THRESHOLD)
            )
        )
        self._clock = clock
        self._last_activity = 0.0
        self._signals: Dict[str, Signal] = {}
        self._lock = threading.Lock()
        self._attached: set = set()
        self._last_mode: Optional[Mode] = None
        self._listeners: list = []

    # -- inputs ---------------------------------------------------------------

    def mark_activity(self, *_args: Any) -> None:
        """Record that the user just interacted (bus subscriber compatible)."""
        with self._lock:
            self._last_activity = self._clock()

    def register_signal(self, name: str, fn: Signal) -> None:
        """Add a signal: ``episodes_pending`` (int), ``conflicted`` (bool),
        ``critical_goal`` (bool)."""
        with self._lock:
            self._signals[name] = fn

    def on_mode_change(self, fn: Callable[[Mode, Mode], None]) -> None:
        self._listeners.append(fn)

    def attach(self, bus: Any) -> None:
        """Watch *bus* for user activity (idempotent per bus)."""
        if bus is None or id(bus) in self._attached:
            return
        from openjarvis.core.events import EventType

        bus.subscribe(EventType.CHAT_EXCHANGE_COMPLETED, self.mark_activity)
        self._attached.add(id(bus))

    def _signal(self, name: str, default: Any) -> Any:
        fn = self._signals.get(name)
        if fn is None:
            return default
        try:
            return fn()
        except Exception:
            logger.debug("Tempo signal %s failed", name, exc_info=True)
            return default

    # -- outputs --------------------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        now = self._clock()
        idle_s = now - self._last_activity if self._last_activity else None
        user_active = idle_s is not None and idle_s < self.focus_window_s
        critical = bool(self._signal("critical_goal", False))
        pending = int(self._signal("episodes_pending", 0) or 0)
        conflicted = bool(self._signal("conflicted", False))
        if user_active or critical:
            mode = Mode.FOCUS
            reason = "user active" if user_active else "critical goal open"
        elif pending >= self.rest_threshold or conflicted:
            mode = Mode.REST
            reason = (
                f"{pending} episodes to consolidate"
                if pending >= self.rest_threshold
                else "self-model conflicted"
            )
        else:
            mode = Mode.CALM
            reason = "idle"
        self._notify(mode)
        return {
            "mode": mode.value,
            "reason": reason,
            "idle_seconds": None if idle_s is None else round(idle_s, 1),
            "episodes_pending": pending,
            "rest_threshold": self.rest_threshold,
            "conflicted": conflicted,
            "critical_goal": critical,
        }

    def mode(self) -> Mode:
        return Mode(self.snapshot()["mode"])

    def _notify(self, mode: Mode) -> None:
        previous, self._last_mode = self._last_mode, mode
        if previous is not None and previous != mode:
            for fn in list(self._listeners):
                try:
                    fn(previous, mode)
                except Exception:
                    logger.debug("Tempo listener failed", exc_info=True)

    def allows(self, operator_id: str) -> bool:
        modes = OPERATOR_MODES.get(operator_id)
        return True if modes is None else self.mode() in modes


# ---------------------------------------------------------------------------
# Process-wide instance and scheduler hook
# ---------------------------------------------------------------------------

_tempo: Optional[Tempo] = None
_tempo_lock = threading.Lock()


def get_tempo() -> Tempo:
    global _tempo
    with _tempo_lock:
        if _tempo is None:
            _tempo = Tempo()
            _register_default_signals(_tempo)
            _tempo.on_mode_change(_publish_mode_change)
        return _tempo


def _publish_mode_change(previous: Mode, current: Mode) -> None:
    from openjarvis.mind.events import publish

    publish(None, "tempo", {"from": previous.value, "to": current.value})


def set_tempo(tempo: Optional[Tempo]) -> None:
    """Replace the process-wide Tempo (tests)."""
    global _tempo
    with _tempo_lock:
        _tempo = tempo


def _register_default_signals(tempo: Tempo) -> None:
    def episodes_pending() -> int:
        from openjarvis.memory.hindsight import get_configured_store

        store = get_configured_store()
        return len(store.unconsolidated_episodes(limit=500)) if store else 0

    def conflicted() -> bool:
        from openjarvis.mind.compass import get_compass

        compass = get_compass(create=False)
        return compass.is_conflicted() if compass else False

    tempo.register_signal("episodes_pending", episodes_pending)
    tempo.register_signal("conflicted", conflicted)


def maybe_defer(scheduler: Any, task: Any) -> bool:
    """Scheduler hook: push a gated operator's run back if Tempo says not now.

    Returns True when the task was deferred and must not run this tick.
    """
    operator_id = (getattr(task, "metadata", None) or {}).get("operator_id", "")
    if operator_id not in OPERATOR_MODES:
        return False
    tempo = get_tempo()
    tempo.attach(getattr(scheduler, "_bus", None))
    if tempo.allows(operator_id):
        return False
    next_run = (
        datetime.now(timezone.utc) + timedelta(seconds=DEFER_SECONDS)
    ).isoformat()
    with scheduler._lock:
        d = scheduler._store.get_task(task.id)
        if d is not None:
            d["next_run"] = next_run
            scheduler._store.update_task(d)
    logger.debug("Tempo deferred %s (mode=%s)", operator_id, tempo.mode().value)
    return True


__all__ = [
    "DEFER_SECONDS",
    "Mode",
    "OPERATOR_MODES",
    "Tempo",
    "get_tempo",
    "maybe_defer",
    "set_tempo",
]
