# Fork changes

This is a personal fork of [open-jarvis/OpenJarvis](https://github.com/open-jarvis/OpenJarvis)
that ports features from SageAI. It pulls upstream regularly, so fork code
lives in new files wherever possible. This file lists every edit to an
upstream file, so merge conflicts are quick to resolve.

Sync routine: `git fetch upstream && git merge upstream/main`, then
`make test`. If upstream ships its own fix for something below, take theirs
and delete ours.

Edits in upstream files are marked with a `# fork` comment.

## 1. Human approval gate for risky tool calls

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
