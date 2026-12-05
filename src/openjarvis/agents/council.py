"""Council: a propose, critique, decide agent (fork addition, see FORK_CHANGES.md).

Ported from SageAI's Manas workspace (``core/manas_workspace.py``) and Buddhi
arbiter (``core/buddhi_arbiter.py``). For a hard question, three roles answer
in turn:

* **Pitch** drafts the best answer it can, with the normal system prompt
  (persona files, Compass goals) and the conversation so far.
* **Doubt** looks for unverified assumptions, likely hallucinations, missed
  edge cases and ways to harden the draft.
* **Verdict** weighs both and returns JSON: the final reply plus a reusable
  insight, a short tag, the self-model's coherence, an optional new goal and
  an optional concept-graph edge.

That is three model calls, which on a small local model triples latency. So
Council is opt-in (``agent = "council"``) and routes through OpenJarvis's
complexity scorer: queries below ``OPENJARVIS_COUNCIL_MIN_SCORE`` (default
0.30, OpenJarvis's "moderate" tier and up) get a single direct answer.

What Verdict learns is kept, best effort and only where the user already
uses the feature: the insight goes to Hindsight as a SKILL memory, coherence
and the new goal go to Compass, and the edge goes to the knowledge graph.
Nothing new is created on disk by Council itself.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, Optional

from openjarvis.agents._stubs import AgentContext, AgentResult, BaseAgent
from openjarvis.core.registry import AgentRegistry
from openjarvis.core.types import Message, Role

logger = logging.getLogger(__name__)

DEFAULT_MIN_SCORE = 0.30

DOUBT_PROMPT = """You are Doubt, the critical reviewer in a three-step answer
process. Protect the user from hallucinations, false premises, unverified technical
assumptions and logical gaps. You do not write the final answer.

Critique the draft with rigor:
1. Which claims are unverified, likely wrong, or invented?
2. Which real-world constraints, edge cases or failure modes are missing?
3. How should the answer be corrected, hardened or verified?
Be concise and specific. If the draft is solid, say so briefly."""

VERDICT_PROMPT = """You are Verdict, the final decision-maker in a three-step
answer process. Weigh the draft (Pitch) against the critique (Doubt) and
write the answer the user will actually see. Keep what is right, fix what
Doubt showed is wrong, and say plainly when something can't be verified.
No filler.

Respond with ONLY a JSON object with these keys:
{
  "reply": "the final answer for the user, in Markdown",
  "reasoning": "one or two sentences on how you settled the disagreement",
  "insight": "one reusable problem-solving lesson from this exchange, or null",
  "tag": "short_snake_case_category",
  "coherence": "clear | strained | conflicted",
  "new_goal": "an open question worth reflecting on later, or null",
  "graph_edge": {"source": "A", "relation": "relates_to", "target": "B"} or null
}"""

_COHERENCE = {"clear", "strained", "conflicted"}


def _min_score() -> float:
    try:
        return float(
            os.environ.get("OPENJARVIS_COUNCIL_MIN_SCORE", "") or DEFAULT_MIN_SCORE
        )
    except ValueError:
        return DEFAULT_MIN_SCORE


def parse_verdict(text: str) -> Optional[Dict[str, Any]]:
    """Extract the Verdict JSON object from model output, or None."""
    if not text:
        return None
    text = BaseAgent._strip_think_tags(text)
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fenced.group(1)] if fenced else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    for raw in candidates:
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict) and isinstance(data.get("reply"), str):
            return data
    return None


@AgentRegistry.register("council")
class CouncilAgent(BaseAgent):
    """Pitch, Doubt, Verdict for hard questions; one direct call otherwise."""

    agent_id = "council"
    supports_managed_tool_fallback = True

    def run(
        self,
        input: str,
        context: Optional[AgentContext] = None,
        **kwargs: Any,
    ) -> AgentResult:
        self._emit_turn_start(input)
        from openjarvis.learning.routing.complexity import score_complexity

        complexity = score_complexity(input)
        pitch_messages = self._build_messages(input, context)
        pitch = self._text(self._generate(pitch_messages))
        meta: Dict[str, Any] = {
            "council": {
                "complexity": round(complexity.score, 3),
                "tier": complexity.tier,
                "deliberated": False,
            }
        }
        if complexity.score < _min_score():
            self._publish_stage("pitch", pitch)
            self._emit_turn_end(content_length=len(pitch))
            return AgentResult(content=pitch, turns=1, metadata=meta)

        self._publish_stage("pitch", pitch)
        doubt = self._text(
            self._generate(
                [
                    Message(role=Role.SYSTEM, content=DOUBT_PROMPT),
                    Message(
                        role=Role.USER,
                        content=f"## Request\n{input}\n\n## Draft (Pitch)\n{pitch}",
                    ),
                ]
            )
        )
        self._publish_stage("doubt", doubt)
        raw_verdict = self._text(
            self._generate(
                [
                    Message(role=Role.SYSTEM, content=VERDICT_PROMPT),
                    Message(
                        role=Role.USER,
                        content=(
                            f"## Request\n{input}\n\n## Pitch\n{pitch}\n\n"
                            f"## Doubt\n{doubt}"
                        ),
                    ),
                ]
            )
        )
        verdict = parse_verdict(raw_verdict)
        if verdict is None:
            logger.info("Council verdict was not valid JSON; using the draft")
            reply = pitch
        else:
            reply = verdict["reply"].strip() or pitch
            self._learn(verdict)
        self._publish_stage("verdict", reply, verdict=verdict)
        meta["council"].update(
            {
                "deliberated": True,
                "doubt": doubt,
                "verdict": verdict,
                "verdict_parsed": verdict is not None,
            }
        )
        self._emit_turn_end(content_length=len(reply))
        return AgentResult(content=reply, turns=3, metadata=meta)

    # -- helpers --------------------------------------------------------------

    def _text(self, result: Dict[str, Any]) -> str:
        return self._strip_think_tags(str(result.get("content", "") or "")).strip()

    def _publish_stage(self, stage: str, text: str, **extra: Any) -> None:
        """Announce a stage on the bus (Mindscope shows these live)."""
        if self._bus is None:
            return
        try:
            from openjarvis.mind.events import publish

            publish(
                self._bus, "council", {"stage": stage, "text": text[:2000], **extra}
            )
        except Exception:
            logger.debug("Council stage event failed", exc_info=True)

    def _learn(self, verdict: Dict[str, Any]) -> None:
        """Keep what Verdict learned, where the user already uses each store."""
        insight = verdict.get("insight")
        if isinstance(insight, str) and insight.strip():
            _remember_insight(insight.strip(), str(verdict.get("tag") or ""))
        coherence = verdict.get("coherence")
        new_goal = verdict.get("new_goal")
        if coherence in _COHERENCE or (isinstance(new_goal, str) and new_goal.strip()):
            _update_compass(coherence, new_goal)
        edge = verdict.get("graph_edge")
        if isinstance(edge, dict):
            _add_graph_edge(edge)


def _remember_insight(insight: str, tag: str) -> None:
    try:
        from openjarvis.memory.hindsight import KIND_SKILL, get_configured_store

        store = get_configured_store()
        if store is not None:
            text = f"{insight} [{tag}]" if tag else insight
            store.remember(
                text[:500], kind=KIND_SKILL, source="council", importance=0.6
            )
    except Exception:
        logger.debug("Council could not store insight", exc_info=True)


def _update_compass(coherence: Any, new_goal: Any) -> None:
    try:
        from openjarvis.mind.compass import get_compass

        compass = get_compass(create=False)
        if compass is None:
            return
        if coherence in _COHERENCE:
            compass.set_state(coherence=coherence)
        if isinstance(new_goal, str) and new_goal.strip():
            compass.add_goal(new_goal, "background")
    except Exception:
        logger.debug("Council could not update Compass", exc_info=True)


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:64]


def _add_graph_edge(edge: Dict[str, Any], db_path: Any = None) -> bool:
    src, tgt = (
        str(edge.get("source") or "").strip(),
        str(edge.get("target") or "").strip(),
    )
    rel = _slug(str(edge.get("relation") or "relates_to")) or "relates_to"
    if not src or not tgt or not _slug(src) or not _slug(tgt):
        return False
    try:
        from openjarvis.tools.storage.knowledge_graph import (
            DEFAULT_CONFIG_DIR,
            Entity,
            KnowledgeGraphMemory,
            Relation,
        )

        path = db_path or (DEFAULT_CONFIG_DIR / "knowledge_graph.db")
        if not os.path.exists(path):
            return False  # only feed a graph the user already keeps
        kg = KnowledgeGraphMemory(db_path=path)
        try:
            for name in (src, tgt):
                if kg.get_entity(f"concept:{_slug(name)}") is None:
                    kg.add_entity(
                        Entity(
                            entity_id=f"concept:{_slug(name)}",
                            entity_type="concept",
                            name=name[:120],
                            properties={"source": "council"},
                        )
                    )
            kg.add_relation(
                Relation(
                    source_id=f"concept:{_slug(src)}",
                    target_id=f"concept:{_slug(tgt)}",
                    relation_type=rel,
                    properties={"source": "council"},
                )
            )
        finally:
            kg.close()
        return True
    except Exception:
        logger.debug("Council could not add graph edge", exc_info=True)
        return False


__all__ = ["CouncilAgent", "parse_verdict"]
