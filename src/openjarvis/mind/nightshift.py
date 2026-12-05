"""Nightshift: sleep-style memory consolidation (fork addition).

Ported from SageAI's ``run_sushupti_consolidation`` and
``consolidate_and_prune``. While the user is away and enough chat episodes
have piled up in Hindsight (Tempo's Rest mode), the ``nightshift`` operator:

1. reviews the unconsolidated episodes (:func:`review`),
2. asks the model to distill them into one standing directive, a short rule
   for how to help this user better, plus an optional rolling summary,
3. commits it (:func:`commit`): the directive is stored in Hindsight as a
   DIRECTIVE memory and written into a managed section of MEMORY.md, which
   every system prompt already includes; the episodes are marked
   consolidated, and idle episodes decay and get pruned.

Safety: only trusted episodes are shown to the model, untrusted ones are
retired without being read, and the directive and summary are run through the
injection scanner before they can reach MEMORY.md.
"""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from openjarvis.memory.hindsight import (
    KIND_DIRECTIVE,
    HindsightStore,
)
from openjarvis.memory.store import TRUST_AUTO, TRUST_UNTRUSTED

logger = logging.getLogger(__name__)

SECTION_START = "<!-- nightshift:start -->"
SECTION_END = "<!-- nightshift:end -->"
SECTION_TITLE = "## Standing directives (Nightshift)"
MAX_DIRECTIVES_IN_FILE = 10
MAX_DIRECTIVE_CHARS = 300
REVIEW_LIMIT = 20

_file_lock = threading.Lock()


def _scanner() -> Any:
    try:
        from openjarvis.security.injection_scanner import InjectionScanner

        return InjectionScanner()
    except Exception:
        return None


def _is_clean(text: str, scanner: Any) -> bool:
    if scanner is None:
        return True
    try:
        result = scanner.scan(text)
    except Exception:
        return True
    return result is None or getattr(result, "is_clean", True)


def review(store: HindsightStore, limit: int = REVIEW_LIMIT) -> Dict[str, Any]:
    """Episodes waiting for consolidation, plus the current directives."""
    pending = store.unconsolidated_episodes(limit=500)
    untrusted = [m.id for m in pending if not m.trusted_for_recall]
    if untrusted:
        # Never show quarantined text to the consolidating model.
        store.mark_consolidated(untrusted)
    episodes = [m for m in pending if m.trusted_for_recall][:limit]
    directives = [
        m.text for m in store.memories([KIND_DIRECTIVE]) if m.trusted_for_recall
    ]
    return {
        "episodes": [{"id": m.id, "text": m.text} for m in episodes],
        "pending_total": len(pending) - len(untrusted),
        "retired_untrusted": len(untrusted),
        "directives": directives[-MAX_DIRECTIVES_IN_FILE:],
    }


def commit(
    store: HindsightStore,
    directive: str,
    episode_ids: Iterable[int],
    *,
    summary: str = "",
    memory_path: Optional[Path] = None,
    scanner: Any = "default",
) -> Dict[str, Any]:
    """Store a distilled directive, retire its episodes, decay and prune."""
    if scanner == "default":
        scanner = _scanner()
    directive = re.sub(r"\s+", " ", (directive or "")).strip()[:MAX_DIRECTIVE_CHARS]
    pending = {m.id for m in store.unconsolidated_episodes(limit=500)}
    ids = [int(i) for i in episode_ids if int(i) in pending]
    result: Dict[str, Any] = {
        "directive_stored": False,
        "written_to_memory_md": False,
        "summary_stored": False,
        "consolidated": 0,
    }
    if directive:
        clean = _is_clean(directive, scanner)
        store.remember(
            directive,
            kind=KIND_DIRECTIVE,
            source="nightshift",
            trust=TRUST_AUTO if clean else TRUST_UNTRUSTED,
            importance=0.8,
        )
        result["directive_stored"] = True
        if clean and memory_path is not None:
            directives = [
                m.text for m in store.memories([KIND_DIRECTIVE]) if m.trusted_for_recall
            ]
            write_directives(memory_path, directives[-MAX_DIRECTIVES_IN_FILE:])
            result["written_to_memory_md"] = True
        elif not clean:
            logger.info("Nightshift directive flagged by scanner; quarantined")
    summary = (summary or "").strip()
    if summary and _is_clean(summary, scanner):
        store.set_summary(summary[:2000])
        result["summary_stored"] = True
    result["consolidated"] = store.mark_consolidated(ids)
    result.update(store.decay_and_prune())
    from openjarvis.mind.events import publish

    publish(
        None,
        "nightshift",
        {
            **result,
            "directive": directive if result["written_to_memory_md"] else "",
        },
    )
    return result


def write_directives(path: Path, directives: List[str]) -> None:
    """Rewrite the managed Nightshift section of MEMORY.md, keeping the rest."""
    path = Path(path).expanduser()
    body = "\n".join(f"- {d}" for d in directives) or "- (none yet)"
    section = f"{SECTION_START}\n{SECTION_TITLE}\n\n{body}\n{SECTION_END}"
    with _file_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if SECTION_START in text and SECTION_END in text:
            before, rest = text.split(SECTION_START, 1)
            _, after = rest.split(SECTION_END, 1)
            new = before + section + after
        else:
            new = (text.rstrip() + "\n\n" if text.strip() else "") + section + "\n"
        path.write_text(new, encoding="utf-8")


__all__ = ["commit", "review", "write_directives"]
