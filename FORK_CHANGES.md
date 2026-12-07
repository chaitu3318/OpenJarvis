# Fork changes

This is a personal fork of [open-jarvis/OpenJarvis](https://github.com/open-jarvis/OpenJarvis)
that ports features from SageAI. It pulls upstream regularly, so fork code
lives in new files wherever possible. This file lists every edit to an
upstream file, so merge conflicts are quick to resolve.

Sync routine: `git fetch upstream && git merge upstream/main`, then
`make test`. If upstream ships its own fix for something below, take theirs
and delete ours.

Edits in upstream files are marked with a `# fork` comment.

## 1. Gatekeeper: human approval for risky tool calls

New files:

- `src/openjarvis/tools/approval_gate.py`: approval-store confirm callback
  (queues a `tool_call` action, waits for approve/deny, timeout = deny),
  per-call risk checks (`risk_fn`), and a read-only classifier for `shell_exec`.
- `tests/tools/test_approval_gate.py`, `tests/server/test_approval_gate_routes.py`

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/tools/_stubs.py` | In `ToolExecutor.execute`, the confirmation block calls `approval_gate.confirm_tool_call(...)` instead of `self._confirm_callback(prompt)`. | Keep upstream's block and swap the single callback call back to `confirm_tool_call`. |
| `src/openjarvis/server/agent_manager_routes.py` | Import `server_confirm_callback`; the four `confirm_callback=lambda _prompt: True` become `server_confirm_callback(<app state>, agent_id)`. | Re-apply on every `lambda _prompt: True` upstream still has. `test_agent_manager_routes_have_no_always_yes_callbacks` catches new ones. |
| `src/openjarvis/server/agent_manager_routes.py` | The SSE stream loop runs `stream_tool_executor.execute` through `asyncio.to_thread` so waiting for approval doesn't block the event loop. | Keep the `to_thread` wrapper. |

Config: uses upstream's existing `security.enforce_tool_confirmation`
(default `true`). Set it to `false` to restore auto-approve on server paths.
Timeout: `OPENJARVIS_TOOL_APPROVAL_TIMEOUT` seconds (default 300).

## 2. Hindsight: hybrid scored memory

New files:

- `src/openjarvis/memory/hindsight.py`: `HindsightStore`, a `FactStore`
  registered as `hindsight`. Typed memories (FACT, EPISODE, SKILL, SUMMARY,
  DIRECTIVE) in SQLite with FTS5; recall = 0.55 semantic + 0.25 lexical +
  0.15 importance + 0.05 recency (+0.15 pinned); FACTs above 0.88 cosine
  merge; one rolling SUMMARY; idle episodes decay 15%/week, pruned below 0.15.
- `tests/memory/test_hindsight.py`

Turn on with `[memory] backend = "hindsight"`. Embeddings: env
`OPENJARVIS_HINDSIGHT_EMBEDDER` = `hash` (default, no deps), `ollama:<model>`
or `st:<model>`.

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/memory/store.py` | `_ensure_fact_store_backends_registered()` also calls `hindsight.ensure_registered()`. | Re-add the 3 lines at the end of that function. |
| `src/openjarvis/memory/service.py` | `_process` calls `store.record_episode(user, assistant)` after the injection scan, when the store has it. | Keep it after the blocking scan, before extraction. |
| `src/openjarvis/tools/memory_manage.py` | New `recall` action (enum + one dispatch branch calling `hindsight.recall_tool_result`); `entry` description mentions recall. | Re-add the enum value and the branch. |

## 3. Nightshift and Tempo: consolidation and mode regulator

New files:

- `src/openjarvis/mind/tempo.py`: Tempo picks Focus (user active in the last
  5 min, or a critical goal), Rest (user away and 5+ unconsolidated episodes,
  or the self-model is conflicted) or Calm (otherwise). Nightshift only runs
  in Rest, Daydream only in Calm; the scheduler defers them 60 s otherwise.
- `src/openjarvis/mind/nightshift.py`: review episodes, commit one standing
  directive (Hindsight DIRECTIVE + a managed section of MEMORY.md), retire
  the episodes, decay and prune. Scanner-flagged text never reaches MEMORY.md.
- `src/openjarvis/mind/tools.py`: `nightshift` and `tempo_status` tools.
- `src/openjarvis/mind/paths.py`: persona-aware SOUL.md / MEMORY.md paths.
- `src/openjarvis/tools/fork_tools.py`: imports every fork tool module.
- `src/openjarvis/operators/data/nightshift.toml`
- `tests/mind/test_tempo_nightshift.py`

Settings (env): `OPENJARVIS_TEMPO_FOCUS_WINDOW` (s, default 300),
`OPENJARVIS_TEMPO_REST_THRESHOLD` (episodes, default 5).

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/tools/__init__.py` | `"fork_tools"` added to `_BUILTIN_TOOL_MODULES`. All later fork tools register through it. | Re-add the one entry. |
| `src/openjarvis/scheduler/scheduler.py` | `_execute_task` starts with `if maybe_defer(self, task): return` (Tempo). | Keep it as the first statement. |

## 4. Compass and Daydream: self-model and idle reflection

New files:

- `src/openjarvis/mind/compass.py`: state (coherence, tension), open goals
  with priorities, and a narrative kept in a managed section of SOUL.md.
  Stored in `compass.db` next to the active persona's SOUL.md; nothing is
  created until first use. Goal, insight and narrative text are scanned.
- `compass` tool in `src/openjarvis/mind/tools.py`; Daydream reflections are
  also saved to Hindsight as episodes so Nightshift can learn from them.
- `src/openjarvis/operators/data/daydream.toml` (runs only in Tempo's Calm).
- `tests/mind/test_compass_daydream.py`

Tempo now registers a `conflicted` signal from Compass.

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/prompt/builder.py` | New `_compass_section()`; `build()` and `sections()` add the Compass section (top 3 open goals, non-clear state) in the dynamic suffix, before Session Context. | Re-add the helper and the two `if compass:` blocks. |

## 5. Council: propose, critique, decide

New files:

- `src/openjarvis/agents/council.py`: `CouncilAgent` registered as
  `council`. Pitch drafts, Doubt critiques, Verdict returns JSON (reply,
  insight, tag, coherence, new goal, graph edge). Queries below
  `OPENJARVIS_COUNCIL_MIN_SCORE` (default 0.30, the "moderate" complexity
  tier) get one direct call. Verdict's lessons go to Hindsight (SKILL),
  Compass (coherence, background goal) and the knowledge graph, only where
  the user already uses each.
- `src/openjarvis/mind/events.py`: `publish()` for mind events, a no-op until
  Mindscope adds the event types.
- `tests/agents/test_council.py`

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/agents/__init__.py` | `import openjarvis.agents.council` in a try block, before the hybrid agents. | Re-add the try block. |

## 6. Mindscope: live view of the assistant's thinking

New files:

- `src/openjarvis/server/mindscope_routes.py`: `GET /v1/mindscope` returns
  Tempo's mode, Compass, Hindsight counts and top memories (untrusted text
  never returned), recent mind events and the concept graph (read-only).
- `src/openjarvis/mind/events.py` now keeps a 200-event ring buffer and
  publishes `mind_*` events on the bus. Hindsight recall, Council stages,
  Nightshift commits, Tempo mode changes and Compass goal/state changes all
  publish.
- `frontend/src/components/Dashboard/Mindscope.tsx` (+ test): dashboard
  panel polling every 3 s.
- `tests/server/test_mindscope_routes.py`

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/core/events.py` | Five `MIND_*` members at the end of `EventType`. | Re-add them. |
| `src/openjarvis/server/ws_bridge.py` | The five `MIND_*` types added to `_AGENT_EVENTS`. | Re-add them. |
| `src/openjarvis/server/api_routes.py` | `include_all_routes` includes the Mindscope router after the approval router. | Re-add the import and `include_router`. |
| `frontend/src/pages/DashboardPage.tsx` | Imports and renders `<Mindscope />` after `<TraceDebugger />`. | Re-add both lines. |

## 7. Scrubber: personal data scrubbing for shared skills

New files:

- `src/openjarvis/security/scrubber.py`: SageAI's `PII_PATTERNS` (email,
  phone, SSN, Windows/Unix home paths, API tokens) plus private keys, card
  numbers (Luhn-checked), bearer tokens and `password = ...` style secrets.
  `export_skill_dir()` copies a skill scrubbed, leaving out hidden, linked,
  binary and oversized files.
- `src/openjarvis/cli/skill_export_cmd.py`: `jarvis skill export <name>
  [--out file.zip|dir] [--strict]`.
- `tests/security/test_scrubber.py`

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/cli/skill_cmd.py` | At the end: import `export` and `skill.add_command(...)`. | Re-add the two lines before `__all__`. |

## 8. Wayfinder and Pricewatch: flight search and price tracking

New files:

- `src/openjarvis/travel/wayfinder.py`: SageAI's airport index and
  `resolve_iata`, pre-filled Google Flights / Kayak / Skyscanner links, and
  live fares from the first configured provider (Amadeus
  `AMADEUS_CLIENT_ID`+`AMADEUS_CLIENT_SECRET`, SerpApi `SERPAPI_KEY`, Duffel
  `DUFFEL_API_KEY`). Provider errors never hide the links.
- `src/openjarvis/travel/pricewatch.py`: SQLite watches
  (`<config dir>/pricewatch.db`, or `OPENJARVIS_PRICEWATCH_DB`) for product
  pages and flight routes, price history, and one alert per new low at or
  under the target. Product pages are fetched with the SSRF guard on every
  redirect hop. Alerts go to Mindscope as `pricewatch` events.
- `src/openjarvis/travel/tools.py`: tools `lookup_airport`, `search_flights`
  and `pricewatch` (add, list, check, history, remove). Read-only: nothing
  books or buys.
- `src/openjarvis/operators/data/pricewatch.toml`: checks every 6 hours.
- `tests/travel/test_wayfinder_pricewatch.py`

Edits to fork files only: `tools/fork_tools.py` lists `openjarvis.travel.tools`;
`Mindscope.tsx` describes `pricewatch` events.

## 9. Profiles: separate users on one install

New files:

- `src/openjarvis/profiles.py`: profiles live at `<root>/profiles/<name>/`,
  each a full OpenJarvis home (config, credentials, every database,
  SOUL/USER/MEMORY.md, skills, logs). Creating one copies the shared
  `config.toml` (absolute paths into the shared root are repointed) and
  `SOUL.md`; credentials only with `--share-credentials`.
- `src/openjarvis/cli/profile_cmd.py`: `jarvis profile list | create |
  remove | path | env | run NAME -- <command>`.
- `tests/core/test_profiles.py`

Edits to upstream files:

| File | Edit | If it conflicts |
|---|---|---|
| `src/openjarvis/core/paths.py` | `get_config_dir()` now calls the old body, renamed `get_base_dir()`, and returns `profiles.profile_dir(...)` when `OPENJARVIS_PROFILE` is set. | Keep upstream's resolution in `get_base_dir()` and re-add the 4-line profile check in `get_config_dir()`. |
| `src/openjarvis/cli/__init__.py` | Import `profile` and `cli.add_command(profile, "profile")`, both marked `# fork: Profiles`. | Re-add the two lines. |
