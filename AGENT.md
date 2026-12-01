# AGENT.md — instructions for the next implementing agent

You are working on **terminal-agent**, a terminal AI agent that chats with an
OpenAI-compatible LLM and acts on the machine through three tools:
`read_file`, `write_file`, `run_bash`.

`plan.md` is the source of truth for the roadmap. This file is the working
handoff: read it before starting Phase 2 or Phase 3.

---

## 1. Current status

- **Phase 1 (Core single-agent MVP) is complete.**
  - 1.0 Scaffold & config
  - 1.1 LLM client & chat REPL
  - 1.2 Tool system (`read_file`, `write_file`, `run_bash`)
  - 1.3 Agent tool-calling loop
  - 1.4 UX, confirmations, logging, hardening
- Offline suite: `pytest -m "not live" -q` → **81 passed**.
- Live suite: `pytest -m live -q` → **10 passed** (needs a valid key in `.env`).
- Phase 2 (context engineering) and Phase 3 (multi-agent orchestration) are
  **not started**.

Do not start a sub-phase until the previous sub-phase's Test Gate passes.

---

## 2. Setup and commands

```bash
cd "/Users/aryagupta/Desktop/fun-project/terminal agent"
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env          # then set LLM_API_KEY
agent --version
agent --prompt "Reply with exactly: PONG" --yes
agent                          # interactive REPL
```

Tests:

```bash
pytest -m "not live" -q        # must always pass; no network
pytest -m live -q              # needs a real key; auto-skips when none is set
```

`.env` is git-ignored. `.env.example` is committed and must stay in sync with
`Settings`.

---

## 3. Repository map

```text
src/terminal_agent/
├── __init__.py        # __version__
├── __main__.py        # python -m terminal_agent
├── config.py          # .env loading, validation, frozen Settings
├── llm.py             # LLMClient ABC, OpenAICompatClient, FakeLLM, message types
├── agent.py           # Agent.run_turn() tool-calling loop, parse_tool_args()
├── prompts.py         # build_system_prompt(settings, registry)
├── cli.py             # TerminalAgentCLI, main(), REPL, one-shot, confirmations
├── logging.py         # SessionLogger (JSONL + secret redaction)
└── tools/
    ├── base.py        # Tool, ToolResult, ToolRegistry, ToolError, truncation
    ├── safety.py      # resolve_in_workspace(), BASH_DENYLIST
    ├── files.py       # read_file, write_file
    ├── bash.py        # run_bash (process-group timeout kill)
    └── __init__.py    # build_default_registry(settings)

tests/
├── conftest.py            # clean_env, workspace, settings, registry fixtures
├── test_config.py
├── test_llm.py
├── test_cli.py
├── test_cli_ux.py
├── test_registry.py
├── test_tools_files.py
├── test_tools_bash.py
├── test_safety_ux.py
├── test_agent_loop.py
└── live/test_live_e2e.py  # @pytest.mark.live, auto-skips without a key
```

---

## 4. Architecture and seams (do not break these)

These seams exist specifically so Phase 2 and Phase 3 can be added without a
rewrite.

### `LLMClient` interface — `llm.py`

```python
class LLMClient(ABC):
    model: str
    def chat(self, messages, tools=None, **kwargs) -> AssistantMessage: ...
    def check_tool_support(self) -> bool: ...
    def set_model(self, model: str) -> None: ...
```

- `OpenAICompatClient` is the production implementation.
- `FakeLLM(responses, model=..., tool_support=...)` is the test double. It pops
  scripted responses in order and records every `messages`/`tools` list it
  receives in `.calls`, so tests can assert on exact conversation history.

Message types: `AssistantMessage(content, tool_calls, usage)`,
`ToolCall(id, name, arguments_json, parsed_args)`, `Usage(prompt_tokens,
completion_tokens, total_tokens)`. `AssistantMessage.to_message_dict()` emits
the exact OpenAI assistant format.

### `Agent` — `agent.py`

```python
Agent(llm, registry, settings, *, confirm=None, on_event=None,
      messages=None, tools_enabled=True)
agent.run_turn(user_input: str) -> str
```

- Owns the tool-calling loop: append user → `llm.chat` → append assistant →
  execute tool calls → append tool messages → repeat until final text or
  `settings.max_steps`.
- **`messages` is injectable.** Phase 2/3 must use this instead of creating a
  parallel history.
- **`on_event`** receives dicts with `type` in `llm_start`, `llm_end`,
  `tool_call`, `tool_result`, `cancelled`. Keep this event shape stable; the CLI
  and logger depend on it. The CLI uses `llm_start`/`llm_end` to scope the
  "Thinking…" spinner to the network call only, so it never hides a
  confirmation prompt.
- `parse_tool_args()` strips markdown code fences and maps `""`/`None` → `{}`.
- On `KeyboardInterrupt`, every seen `tool_call_id` still gets a tool response
  (`"Cancelled by user"`), then an assistant `"Cancelled by user."` message, so
  the next API call is valid.

### `ToolRegistry` — `tools/base.py`

`register`, `get`, `names`, `schemas`, `subset(names)`, `execute(name, args)`.

- **`subset(names)` is the Phase 3 seam** for restricted sub-agent tool sets.
- `execute` catches `Exception` (not `BaseException`) and returns
  `ToolResult(ok=False, output="Error: ...")`; a tool never crashes the agent.
- Output is truncated at `MAX_TOOL_OUTPUT = 20_000` chars, keeping head + tail.
- `Tool(name, description, parameters, handler, needs_confirmation=False)`.

### CLI — `cli.py`

`TerminalAgentCLI(settings, llm, *, registry=None, input_func=None, console=None,
error_console=None, logger=None, auto_approve=None, interactive=True)` and
`main(argv=None, llm=None, input_func=None)`.

- `input_func` makes the REPL and confirmation prompts testable without a TTY.
- One-shot mode is non-interactive: without `--yes`, confirmations deny by
  default and never read stdin.
- Slash commands: `/help`, `/reset`, `/model [slug]`, `/workspace [path]`
  (`/cd` alias), `/tools`, `/history`, `/usage`, `/exit`.
- `/workspace` rebuilds the tool registry bound to the new directory and
  refreshes the system prompt; use it to switch projects mid-session.

---

## 5. Configuration contract

Precedence: **CLI overrides > real environment variables > `.env` > defaults.**

- `load_settings(env_file=None, overrides=None) -> Settings`
- `load_settings` reads dotenv values **without mutating `os.environ`** — keep it
  that way so tests stay isolated.
- `.env` discovery when no explicit path is given: `$AGENT_ENV_FILE` (exclusive
  when set) → `./.env` → the checkout's `.env` → `~/.config/smrt-agent/.env`.
  This lets the CLI run from any folder while still finding the key.
- Key lookup: `LLM_API_KEY` → `OPENROUTER_API_KEY` → `OPENAI_API_KEY`.
- `Settings` is a frozen dataclass; `repr()` masks the key as `sk-...abcd`.
- `Settings.is_openrouter` gates OpenRouter-only headers and `extra_body`.
- `Settings.agent_name` (env `AGENT_NAME`, default `smrt agent`) is the display
  name in the banner and prompt.
- When you add config for Phase 2/3, add it to `Settings`, `load_settings`,
  `.env.example`, and the README table.

---

## 6. Testing strategy

| Tier | Marker | Network | Purpose |
|---|---|---|---|
| Unit | none | no | One function/tool in isolation |
| Scripted agent | none | no | Loop logic via `FakeLLM` |
| Live | `@pytest.mark.live` | yes | Real model + real tools |

Rules:

- Write tests **alongside or before** the code.
- Run `pytest -m "not live" -q` after every sub-phase. It must stay green.
- Run `pytest -m live -q` when a real key is present. Live tests auto-skip when
  no key is found (see the `live_settings` fixture in
  `tests/live/test_live_e2e.py`).
- Live tests must use a `tmp_path` workspace and assert on **side effects**
  (file exists, content contains X), not exact wording.
- Live E2E tests already allow one retry via `_run_agent(..., attempts=2)`.
- Offline tests must be fast and hermetic: use `FakeLLM`, `tmp_path`, and the
  `clean_env` fixture (never the developer's real `.env`).

---

## 7. Safety model

- `resolve_in_workspace(path, workspace)` resolves `~`, relative paths, and
  symlinks, then rejects anything outside `AGENT_WORKSPACE`.
- `BASH_DENYLIST` blocks destructive patterns (`rm -rf /`, `rm -rf ~`, `sudo`,
  `mkfs`, `dd if=`, fork bombs, `shutdown`, `reboot`, raw device writes,
  `curl ... | sh`, and redirections to `../`, `~/`, `/etc/`).
- `write_file` and `run_bash` have `needs_confirmation=True`.
- `--yes` / `AGENT_AUTO_APPROVE=true` auto-approves; one-shot without `--yes`
  denies.
- `run_bash` uses `start_new_session=True` and kills the whole process group on
  timeout.
- Keep every new tool confined to the workspace, or make the confinement
  explicit and tested.

---

## 8. Phase 2 — Context engineering (next)

Goal: survive long sessions and large documents without overflowing the context
window or losing key facts. Full spec is in `plan.md` (Phase 2).

Planned work:

1. **Token accounting** — count tokens (tiktoken or provider usage); per-model
   context limits in config.
2. **Context budget manager** — reserve budget for system prompt, tool schemas,
   recent turns, and a response buffer.
3. **Compaction** — when history exceeds ~75% of budget, summarize older turns
   into a conversation-summary message. Always keep the last N turns verbatim,
   and **never split an `assistant(tool_calls)` message from its `tool`
   messages** (otherwise the API returns 400).
4. **Tool-output hygiene** — keep large tool results in full only for the most
   recent turn; replace older ones with short stubs such as
   `[read_file notes.txt: 340 lines, elided]`.
5. **Project memory** — auto-load `AGENT.md` from the workspace into the system
   prompt (this file), and add a `remember` tool that appends facts to
   `.agent/memory.md`.
6. **Large document retrieval** — chunk big files, add
   `search_document(query)` (keyword/BM25 first; embeddings optional later).
7. **Optional `read_pdf`** — one more tool in the registry, no changes
   elsewhere.
8. **Prompt caching** — keep the system prompt and tool schemas byte-stable.

Where to hook in:

- Add a `context.py` (or similar) module and call it from `Agent.run_turn`
  immediately before `self.llm.chat(...)`.
- Keep using `Agent.messages`; do not introduce a second history.
- Add new config to `Settings` + `load_settings` + `.env.example`.
- Add a `remember` tool in `tools/` and register it in
  `build_default_registry`.

Test Gate 2 (from `plan.md`): budget never exceeded over 200 turns; no orphaned
tool messages after compaction; a needle survives 50 filler turns (live);
old tool outputs elided while the latest stays intact; `AGENT.md` rules appear
in the system prompt; a 50k-line file question is answered (live).

---

## 9. Phase 3 — Multi-agent orchestration (later)

Goal: an orchestrator breaks a task into parts and delegates to specialized
sub-agents, each with its own context. Full spec is in `plan.md` (Phase 3).

Planned work:

1. **Sub-agent as a tool** — `delegate(task, agent_type)` builds a fresh `Agent`
   with its own `messages`, a restricted `ToolRegistry.subset([...])`, and a
   role-specific system prompt. Only the final summary returns to the parent.
2. **Agent types** — e.g. `researcher` (read-only), `coder` (files + bash),
   `reviewer` (read-only); define in config/YAML.
3. **Parallelism** — async LLM client; run `delegate` calls concurrently with
   `asyncio.gather` and a concurrency limit.
4. **Guardrails** — max delegation depth (e.g. 2), per-sub-agent step/token
   budgets, a global cost cap, and cancellation that reaches every sub-agent.
5. **Plan / execute / verify** — orchestrator writes a plan, delegates steps,
   then a reviewer agent checks the results.
6. **Tracing** — nested event tree in logs/UI
   (`orchestrator › coder#1 › run_bash`).

The existing seams to build on: `LLMClient` interface, injectable
`Agent.messages`, `ToolRegistry.subset()`, and the `on_event` callback.

Test Gate 3 (from `plan.md`): sub-agent context is isolated; tool subset is
enforced; parallel delegation overlaps (≈1 s, not 2 s); depth limit stops
recursion; a worker hitting its budget returns a partial result; cancelling the
parent stops workers; a live multi-step task completes.

---

## 10. Rules for you, the implementing agent

1. Work **sub-phase by sub-phase**. Do not start one until the previous Test
   Gate passes.
2. Write tests with the code. Run `pytest -m "not live" -q` after every
   sub-phase; run `pytest -m live -q` when a real key is present.
3. Keep the offline suite hermetic and fast. Never depend on the developer's
   real `.env` or network in non-live tests.
4. Preserve the seams in section 4. If you must change one, update the tests,
   the CLI, the logger, and this file together.
5. Never commit `.env` or any secret. Keep `.env.example` current.
6. Update the checklist in `plan.md` and this file when behavior changes.
7. Commit convention: `Phase X.Y: short description`. Push after each sub-phase
   completes and its tests pass.
8. If a live test fails only because the key is invalid/expired, say so
   explicitly instead of weakening the assertion.

---

## 11. Known gotchas

- **Key precedence:** a stale `OPENROUTER_API_KEY` in the shell can shadow a new
  key. `LLM_API_KEY` in `.env` wins because it is checked first; prefer `.env`
  and `unset OPENROUTER_API_KEY` if you see auth errors.
- **OpenAI SDK version:** this environment uses `openai` 3.x, which depends on
  `httpx2`. Test error helpers import `httpx2` with an `httpx` fallback.
- **OpenRouter tool support varies by model.** `OPENROUTER_REQUIRE_TOOLS=true`
  sends `extra_body={"provider": {"require_parameters": True}}`. The
  `check_tool_support()` probe is cached in `.agent/model_caps.json`.
- **DeepSeek quirks:** tool arguments may be wrapped in a code fence or be an
  empty string; `parse_tool_args` handles both.
- **`max_tokens`** is sent (not `max_completion_tokens`).
- **pytest-timeout** default is 30 s; live tests override it with
  `@pytest.mark.timeout(120)`.
- **`.agent/`** (history, logs, model caps) is git-ignored.
- **macOS bash:** timeout kills use process groups; the orphan test uses `ps`.
- **`pyproject.toml`** uses an SPDX `license = "MIT"` string.

---

## 12. Definition of done for any phase

- `pytest -m "not live" -q` is green.
- `pytest -m live -q` is green with a valid key (allow one retry for model
  flakiness).
- New behavior has tests, including a live test when it touches the real model.
- `plan.md` and `AGENT.md` are updated.
- Changes are committed and pushed.
