"""Tests for the fork's Council agent (Pitch, Doubt, Verdict)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from openjarvis.agents import council as cm
from openjarvis.agents.council import CouncilAgent, parse_verdict
from openjarvis.core.events import EventBus

HARD = (
    "Compare three approaches to sharding a Postgres database for a multi-tenant "
    "SaaS app, explain the trade-offs step by step, and recommend one? Also how "
    "would you migrate an existing 2 TB table without downtime?"
)


class FakeEngine:
    engine_id = "fake"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, messages, **kwargs):
        self.calls.append(messages)
        return {"content": self.replies.pop(0)}


def _agent(engine, bus=None):
    return CouncilAgent(engine, "m", temperature=0.1, max_tokens=256, bus=bus)


def test_registered():
    import openjarvis.agents  # noqa: F401
    from openjarvis.core.registry import AgentRegistry

    if not AgentRegistry.contains("council"):
        AgentRegistry.register_value("council", CouncilAgent)
    assert AgentRegistry.get("council") is CouncilAgent


def test_simple_question_is_one_call(monkeypatch):
    engine = FakeEngine(["Paris."])
    result = _agent(engine).run("capital of France?")
    assert result.content == "Paris."
    assert len(engine.calls) == 1
    assert result.metadata["council"]["deliberated"] is False


def test_hard_question_runs_three_roles(monkeypatch):
    verdict = {
        "reply": "Use schema-per-tenant with Citus.",
        "reasoning": "Doubt was right about hotspots.",
        "insight": None,
        "tag": "db_sharding",
        "coherence": "clear",
        "new_goal": None,
        "graph_edge": None,
    }
    engine = FakeEngine(
        [
            "Draft: hash sharding.",
            "Hotspots are ignored.",
            f"```json\n{json.dumps(verdict)}\n```",
        ]
    )
    result = _agent(engine).run(HARD)
    assert result.content == "Use schema-per-tenant with Citus."
    assert result.turns == 3
    meta = result.metadata["council"]
    assert meta["deliberated"] and meta["verdict_parsed"]
    assert meta["doubt"] == "Hotspots are ignored."
    # Doubt and Verdict see the request and the earlier roles' output.
    doubt_user = engine.calls[1][-1].content
    assert "Draft: hash sharding." in doubt_user and HARD in doubt_user
    verdict_user = engine.calls[2][-1].content
    assert "Hotspots are ignored." in verdict_user


def test_bad_verdict_falls_back_to_pitch():
    engine = FakeEngine(["Draft answer.", "critique", "sorry, no json here"])
    result = _agent(engine).run(HARD)
    assert result.content == "Draft answer."
    assert result.metadata["council"]["verdict_parsed"] is False


def test_min_score_env(monkeypatch):
    monkeypatch.setenv("OPENJARVIS_COUNCIL_MIN_SCORE", "0")
    engine = FakeEngine(["a", "b", '{"reply": "c"}'])
    assert _agent(engine).run("hi").content == "c"
    monkeypatch.setenv("OPENJARVIS_COUNCIL_MIN_SCORE", "2")
    engine = FakeEngine(["only"])
    assert _agent(engine).run(HARD).content == "only"


@pytest.mark.parametrize(
    "text,reply",
    [
        ('{"reply": "x"}', "x"),
        ('<think>hmm</think>Here you go: {"reply": "y", "tag": "t"} done', "y"),
        ('```\n{"reply": "z"}\n```', "z"),
        ('{"answer": "no reply key"}', None),
        ("", None),
    ],
)
def test_parse_verdict(text, reply):
    parsed = parse_verdict(text)
    assert (parsed or {}).get("reply") == reply


def test_learning_goes_to_existing_stores(tmp_path, monkeypatch):
    from openjarvis.core.config import MemoryFilesConfig
    from openjarvis.memory import hindsight as hs
    from openjarvis.mind import compass as cmod
    from openjarvis.tools.storage.knowledge_graph import KnowledgeGraphMemory

    store = hs.HindsightStore(tmp_path / "h.db", embedder=hs.hash_embed)
    monkeypatch.setattr(hs, "_configured", store)
    mf = MemoryFilesConfig(soul_path=str(tmp_path / "SOUL.md"))
    cfg = SimpleNamespace(memory_files=mf, memory=SimpleNamespace(backend="hindsight"))
    monkeypatch.setattr("openjarvis.core.config.load_config", lambda *a, **k: cfg)
    cmod.reset_instances()
    cmod.get_compass(cfg)  # the user already uses Compass
    kg_path = tmp_path / "kg.db"
    KnowledgeGraphMemory(db_path=kg_path).close()
    orig = cm._add_graph_edge
    monkeypatch.setattr(cm, "_add_graph_edge", lambda edge: orig(edge, kg_path))

    verdict = {
        "reply": "ok",
        "insight": "Benchmark before sharding.",
        "tag": "db",
        "coherence": "strained",
        "new_goal": "Find the user's current table sizes",
        "graph_edge": {
            "source": "Sharding",
            "relation": "depends on",
            "target": "Tenant ID",
        },
    }
    engine = FakeEngine(["p", "d", json.dumps(verdict)])
    _agent(engine).run(HARD)

    (skill,) = store.memories(["SKILL"])
    assert skill.text == "Benchmark before sharding. [db]"
    c = cmod.get_compass(cfg)
    assert c.state()["coherence"] == "strained"
    assert [g.text for g in c.open_goals()] == ["Find the user's current table sizes"]
    kg = KnowledgeGraphMemory(db_path=kg_path)
    assert kg.relation_count() == 1 and kg.entity_count() == 2
    kg.close()
    store.close()
    cmod.reset_instances()


def test_graph_edge_skipped_without_existing_graph(tmp_path):
    edge = {"source": "A", "relation": "r", "target": "B"}
    assert cm._add_graph_edge(edge, tmp_path / "missing.db") is False
    assert not (tmp_path / "missing.db").exists()
    assert cm._add_graph_edge({"source": "", "target": "B"}, tmp_path / "x.db") is False


def test_stage_events_are_quiet_without_mind_event_types():
    bus = EventBus()
    engine = FakeEngine(["p", "d", '{"reply": "v"}'])
    assert _agent(engine, bus=bus).run(HARD).content == "v"
