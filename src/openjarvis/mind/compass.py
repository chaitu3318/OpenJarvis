"""Compass: the assistant's persistent self-model (fork addition).

Ported from SageAI's ``core/ahamkara_self.py``. Compass keeps:

* a **narrative**: who the assistant is and what it has learned about how to
  help this user. It lives in a managed section of SOUL.md, which every
  system prompt already includes.
* a **state**: coherence (``clear``, ``strained`` or ``conflicted``) and
  tension (``low``, ``medium`` or ``high``). A conflicted self-model makes
  Tempo choose Rest so Nightshift can consolidate.
* **open goals** (SageAI's "stakes"): unresolved things the assistant is
  working towards, with a priority (``critical``, ``active``,
  ``background``). The top three are injected into every system prompt, and
  Daydream reflects on them when the user is away.

Data lives in ``compass.db`` next to the persona files (the config dir, or
``personas/<name>/`` when a persona is active). Nothing is created until the
first write, so users who never use Compass see no change to their prompts.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

PRIORITIES = ("critical", "active", "background")
COHERENCE = ("clear", "strained", "conflicted")
TENSION = ("low", "medium", "high")
STATUS_OPEN = "open"
STATUS_RESOLVED = "resolved"
STATUS_DROPPED = "dropped"

PROMPT_GOALS = 3
MAX_GOAL_CHARS = 300
MAX_NARRATIVE_CHARS = 1500

SECTION_START = "<!-- compass:start -->"
SECTION_END = "<!-- compass:end -->"
SECTION_TITLE = "## Self-model (Compass)"

_PRIORITY_ORDER = "CASE priority WHEN 'critical' THEN 0 WHEN 'active' THEN 1 ELSE 2 END"


@dataclass(slots=True)
class Goal:
    id: int
    text: str
    priority: str
    status: str
    note: str
    created_at: float
    updated_at: float
    last_reflected_at: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "priority": self.priority,
            "status": self.status,
            "note": self.note,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_reflected_at": self.last_reflected_at,
        }


def _clean(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()[:limit]


class Compass:
    """SQLite-backed self-model: state, open goals, narrative section."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        soul_path: Optional[str | Path] = None,
        scanner: Any = "default",
        clock=time.time,
    ) -> None:
        self._db_path = Path(db_path).expanduser()
        self._soul_path = Path(soul_path).expanduser() if soul_path else None
        self._clock = clock
        self._lock = threading.RLock()
        self._scanner = _default_scanner() if scanner == "default" else scanner
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS compass_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                coherence TEXT NOT NULL DEFAULT 'clear',
                tension TEXT NOT NULL DEFAULT 'low',
                updated_at REAL NOT NULL DEFAULT 0
            );
            INSERT OR IGNORE INTO compass_state (id) VALUES (1);
            CREATE TABLE IF NOT EXISTS compass_goals (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                priority TEXT NOT NULL DEFAULT 'active',
                status TEXT NOT NULL DEFAULT 'open',
                note TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                last_reflected_at REAL NOT NULL DEFAULT 0
            );
            """
        )
        self._conn.commit()

    # -- state ----------------------------------------------------------------

    def state(self) -> Dict[str, Any]:
        with self._lock:
            coherence, tension, updated = self._conn.execute(
                "SELECT coherence, tension, updated_at FROM compass_state WHERE id = 1"
            ).fetchone()
        return {"coherence": coherence, "tension": tension, "updated_at": updated}

    def set_state(
        self, *, coherence: Optional[str] = None, tension: Optional[str] = None
    ) -> Dict[str, Any]:
        if coherence is not None and coherence not in COHERENCE:
            raise ValueError(f"coherence must be one of {COHERENCE}")
        if tension is not None and tension not in TENSION:
            raise ValueError(f"tension must be one of {TENSION}")
        with self._lock:
            cur = self.state()
            self._conn.execute(
                "UPDATE compass_state SET coherence = ?, tension = ?, updated_at = ? "
                "WHERE id = 1",
                (
                    coherence or cur["coherence"],
                    tension or cur["tension"],
                    self._clock(),
                ),
            )
            self._conn.commit()
        state = self.state()
        _publish("set_state", state=state)
        return state

    def is_conflicted(self) -> bool:
        return self.state()["coherence"] == "conflicted"

    # -- goals ----------------------------------------------------------------

    def add_goal(self, text: str, priority: str = "active") -> Goal:
        text = _clean(text, MAX_GOAL_CHARS)
        if not text:
            raise ValueError("goal text is empty")
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {PRIORITIES}")
        if not self._is_clean(text):
            raise ValueError("goal text was flagged by the injection scanner")
        now = self._clock()
        with self._lock:
            existing = self._conn.execute(
                "SELECT id FROM compass_goals WHERE status = 'open' "
                "AND lower(text) = lower(?)",
                (text,),
            ).fetchone()
            if existing:
                return self.get_goal(existing[0])  # type: ignore[return-value]
            cur = self._conn.execute(
                "INSERT INTO compass_goals (text, priority, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (text, priority, now, now),
            )
            self._conn.commit()
        goal = self.get_goal(int(cur.lastrowid))
        _publish("add_goal", goal=goal.to_dict())  # type: ignore[union-attr]
        return goal  # type: ignore[return-value]

    def get_goal(self, goal_id: int) -> Optional[Goal]:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, text, priority, status, note, created_at, updated_at, "
                "last_reflected_at FROM compass_goals WHERE id = ?",
                (goal_id,),
            ).fetchone()
        return Goal(*row) if row else None

    def open_goals(self, limit: int = 50) -> List[Goal]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, text, priority, status, note, created_at, updated_at, "
                "last_reflected_at FROM compass_goals WHERE status = 'open' "
                f"ORDER BY {_PRIORITY_ORDER}, created_at ASC LIMIT ?",
                (limit,),
            ).fetchall()
        return [Goal(*r) for r in rows]

    def next_goal_to_reflect(self) -> Optional[Goal]:
        """Highest-priority open goal, least recently reflected on."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, text, priority, status, note, created_at, updated_at, "
                "last_reflected_at FROM compass_goals WHERE status = 'open' "
                f"ORDER BY {_PRIORITY_ORDER}, last_reflected_at ASC, created_at ASC "
                "LIMIT 1"
            ).fetchone()
        return Goal(*row) if row else None

    def has_critical_goal(self) -> bool:
        return any(g.priority == "critical" for g in self.open_goals())

    def reflect(self, goal_id: int, conclusion: str, *, resolved: bool = False) -> Goal:
        """Record a reflection on a goal; optionally resolve it."""
        goal = self.get_goal(goal_id)
        if goal is None or goal.status != STATUS_OPEN:
            raise ValueError(f"no open goal with id {goal_id}")
        conclusion = _clean(conclusion, 600)
        if conclusion and not self._is_clean(conclusion):
            raise ValueError("conclusion was flagged by the injection scanner")
        now = self._clock()
        with self._lock:
            self._conn.execute(
                "UPDATE compass_goals SET note = ?, status = ?, updated_at = ?, "
                "last_reflected_at = ? WHERE id = ?",
                (
                    conclusion or goal.note,
                    STATUS_RESOLVED if resolved else STATUS_OPEN,
                    now,
                    now,
                    goal_id,
                ),
            )
            self._conn.commit()
        goal = self.get_goal(goal_id)
        _publish("reflect", goal=goal.to_dict())  # type: ignore[union-attr]
        return goal  # type: ignore[return-value]

    def close_goal(
        self, goal_id: int, status: str = STATUS_RESOLVED, note: str = ""
    ) -> bool:
        if status not in (STATUS_RESOLVED, STATUS_DROPPED):
            raise ValueError("status must be resolved or dropped")
        with self._lock:
            cur = self._conn.execute(
                "UPDATE compass_goals SET status = ?, note = CASE WHEN ? = '' THEN "
                "note ELSE ? END, updated_at = ? WHERE id = ? AND status = 'open'",
                (status, note, _clean(note, 600), self._clock(), goal_id),
            )
            self._conn.commit()
        if cur.rowcount > 0:
            _publish("close_goal", goal_id=goal_id, status=status)
        return cur.rowcount > 0

    # -- narrative (SOUL.md section) -----------------------------------------

    def narrative(self) -> str:
        if self._soul_path is None or not self._soul_path.exists():
            return ""
        text = self._soul_path.read_text(encoding="utf-8")
        if SECTION_START not in text or SECTION_END not in text:
            return ""
        inner = text.split(SECTION_START, 1)[1].split(SECTION_END, 1)[0]
        return inner.replace(SECTION_TITLE, "", 1).strip()

    def set_narrative(self, narrative: str) -> bool:
        """Replace the managed SOUL.md section. Returns False if flagged."""
        if self._soul_path is None:
            raise ValueError("no SOUL.md path configured (persona 'none'?)")
        narrative = (narrative or "").strip()[:MAX_NARRATIVE_CHARS]
        if not self._is_clean(narrative):
            return False
        section = f"{SECTION_START}\n{SECTION_TITLE}\n\n{narrative}\n{SECTION_END}"
        with self._lock:
            self._soul_path.parent.mkdir(parents=True, exist_ok=True)
            text = (
                self._soul_path.read_text(encoding="utf-8")
                if self._soul_path.exists()
                else ""
            )
            if SECTION_START in text and SECTION_END in text:
                before, rest = text.split(SECTION_START, 1)
                after = rest.split(SECTION_END, 1)[1]
                new = before + section + after
            else:
                new = (text.rstrip() + "\n\n" if text.strip() else "") + section + "\n"
            self._soul_path.write_text(new, encoding="utf-8")
        return True

    def add_insight(self, insight: str) -> bool:
        """Append one learned insight to the narrative (SageAI's growth step)."""
        insight = _clean(insight, 300)
        if not insight:
            return False
        current = self.narrative()
        lines = [ln for ln in current.splitlines() if ln.strip()]
        lines.append(f"- {insight}")
        # Keep the newest insights within the size budget.
        while lines and len("\n".join(lines)) > MAX_NARRATIVE_CHARS:
            lines.pop(0)
        return self.set_narrative("\n".join(lines))

    # -- views ----------------------------------------------------------------

    def snapshot(self) -> Dict[str, Any]:
        return {
            **self.state(),
            "narrative": self.narrative(),
            "open_goals": [g.to_dict() for g in self.open_goals()],
        }

    def prompt_section(self) -> str:
        goals = self.open_goals(limit=PROMPT_GOALS)
        state = self.state()
        if not goals and state["coherence"] == "clear":
            return ""
        lines = ["## Open goals (Compass)", ""]
        for g in goals:
            lines.append(f"- [{g.priority}] #{g.id} {g.text}")
        if not goals:
            lines.append("- (none)")
        if state["coherence"] != "clear":
            lines.append("")
            lines.append(
                f"Self-model is {state['coherence']} (tension {state['tension']}):"
                " be careful, check assumptions, and say when you are unsure."
            )
        return "\n".join(lines)

    def _is_clean(self, text: str) -> bool:
        if self._scanner is None or not text:
            return True
        try:
            result = self._scanner.scan(text)
        except Exception:
            return True
        return result is None or getattr(result, "is_clean", True)

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _publish(action: str, **data: Any) -> None:
    try:
        from openjarvis.mind.events import publish

        publish(None, "compass", {"action": action, **data})
    except Exception:
        pass


def _default_scanner() -> Any:
    try:
        from openjarvis.security.injection_scanner import InjectionScanner

        return InjectionScanner()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Process-wide access
# ---------------------------------------------------------------------------

_instances: Dict[str, Compass] = {}
_instances_lock = threading.Lock()


def _db_path_for(mf: Any) -> Optional[Path]:
    """compass.db sits next to the active persona's SOUL.md."""
    soul = getattr(mf, "soul_path", "")
    if not soul:
        return None
    return Path(soul).expanduser().parent / "compass.db"


def _instance(db: Path, soul_path: str) -> Compass:
    key = str(db)
    with _instances_lock:
        inst = _instances.get(key)
        if inst is None:
            inst = Compass(db, soul_path=soul_path or None)
            _instances[key] = inst
        return inst


def get_compass(config: Any = None, *, create: bool = True) -> Optional[Compass]:
    """Compass for the active persona; None if persona is "none" or (with
    ``create=False``) if it was never used."""
    from openjarvis.mind.paths import persona_files

    mf = persona_files(config)
    db = _db_path_for(mf)
    if db is None or (not create and not db.exists()):
        return None
    return _instance(db, mf.soul_path)


def prompt_section(mf: Any) -> str:
    """Section for SystemPromptBuilder: top open goals and non-clear state.

    Never raises and never creates files.
    """
    try:
        db = _db_path_for(mf)
        if db is None or not db.exists():
            return ""
        return _instance(db, mf.soul_path).prompt_section()
    except Exception:
        logger.debug("Compass prompt section failed", exc_info=True)
        return ""


def reset_instances() -> None:
    """Close and forget cached instances (tests)."""
    with _instances_lock:
        for inst in _instances.values():
            try:
                inst.close()
            except Exception:
                pass
        _instances.clear()


__all__ = [
    "COHERENCE",
    "PRIORITIES",
    "TENSION",
    "Compass",
    "Goal",
    "get_compass",
    "prompt_section",
    "reset_instances",
]
