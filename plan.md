# Terminal Agent — Implementation Plan

A terminal-based AI agent that reads its LLM API key from .env, chats with you in the terminal,
and can act on your machine through tools: *read file, write file, run bash*.

- *Phase 1 (now):* Core single-agent MVP, built in sub-phases 1.0 → 1.4. Each sub-phase has a *Test Gate*.
- *Phase 2 (later):* Context engineering.
- *Phase 3 (later):* Multi-agent orchestration.

> *Rule for the implementing agent:* do not start a sub-phase until the previous sub-phase's
> Test Gate passes. Write the tests in the gate alongside (or before) the code. Run
> pytest -m "not live" after every sub-phase; run pytest -m live when a real key is present.

---

## 0. Assumptions & Decisions

| Topic | Decision | Why |
|---|---|---|
| Language | Python 3.11+ | Already installed; best LLM / agent ecosystem (see Phase 2–3 needs) |
| LLM provider | *OpenRouter* by default, through the openai SDK pointed at https://openrouter.ai/api/v1 | OpenRouter's API is OpenAI-compatible; changing LLM_BASE_URL switches to OpenAI, Groq, Ollama, vLLM, etc. with no code change |
| Default model | *DeepSeek* (deepseek/deepseek-chat), configurable via LLM_MODEL, --model flag, or /model command | Cheap, strong at tool calling; any OpenRouter model slug can be swapped in |
| Config | .env loaded with python-dotenv | Requirement |
| Tool calling | Native OpenAI "tools" / function-calling format | Most widely supported format |
| Terminal UI | rich (output) + prompt_toolkit (input history) | Markdown rendering, spinners, nice prompts |
| Tests | pytest, pytest-timeout | |
| Safety | All file tools confined to a *workspace root*; bash requires confirmation | Prevents accidental damage |

### .env contract

dotenv
# --- LLM provider (all configurable; defaults shown) ---
LLM_API_KEY=sk-or-v1-...                          # required (fallbacks: OPENROUTER_API_KEY, OPENAI_API_KEY)
LLM_BASE_URL=https://openrouter.ai/api/v1         # any OpenAI-compatible endpoint
LLM_MODEL=deepseek/deepseek-chat                  # any model slug from openrouter.ai/models
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=4096                               # max tokens per response
LLM_TIMEOUT=120                                   # seconds per request

# --- OpenRouter-specific (optional, ignored by other providers) ---
OPENROUTER_APP_NAME=terminal-agent                # sent as X-Title header (shows in OpenRouter dashboard)
OPENROUTER_REQUIRE_TOOLS=true                     # route only to providers that support tool calling

# --- Agent behaviour ---
AGENT_MAX_STEPS=20                    # max tool-call iterations per user turn
AGENT_BASH_TIMEOUT=60                 # seconds
AGENT_WORKSPACE=.                     # root directory tools are allowed to touch
AGENT_AUTO_APPROVE=false              # true = skip confirmation prompts (dangerous)


.env is git-ignored; .env.example (no secrets) is committed.

*Precedence for every setting:* CLI flag (--model, --base-url) > shell environment variable > .env > default in config.py.

### OpenRouter + DeepSeek notes
- *Tool-calling support differs by model.* deepseek/deepseek-chat (V3 family) supports tools. Reasoning models like deepseek/deepseek-r1 may not support tools, or support them unreliably. The agent detects this (see Phase 1.1) and gives a clear error instead of failing silently.
- *Provider routing:* OpenRouter sends each model request to one of several upstream providers, and some of those ignore the tools parameter. With OPENROUTER_REQUIRE_TOOLS=true we send extra_body={"provider": {"require_parameters": True}}, so OpenRouter only uses providers that honour every parameter in the request.
- *Malformed tool arguments:* DeepSeek sometimes returns tool arguments that are not valid JSON, or wraps them in a code fence. Phase 1.3 handles this by stripping fences, retrying the parse, and otherwise sending the error back to the model.

---

## 1. Target Architecture


┌──────────────────────────────────────────────────────────────┐
│ cli.py  (REPL / one-shot --prompt, slash commands, rich UI)  │
└───────────────┬──────────────────────────────────────────────┘
                │ user text                ▲ events (tool_call, tool_result, final)
                ▼                          │
┌──────────────────────────────────────────────────────────────┐
│ agent.py  Agent.run_turn()  — the tool-calling loop          │
│   messages[] ──► LLMClient.chat(messages, tool_schemas)      │
│   ◄── assistant msg (text | tool_calls)                      │
│   tool_calls ──► ToolRegistry.execute() ──► tool messages    │
│   repeat until final text or max_steps                       │
└───────┬───────────────────────────────┬──────────────────────┘
        ▼                               ▼
┌───────────────────┐        ┌────────────────────────────────┐
│ llm.py            │        │ tools/                         │
│  LLMClient (ABC)  │        │  base.py   Tool, Registry      │
│  OpenAICompat-    │        │  files.py  read_file/write_file│
│    Client         │        │                                │
│  FakeLLM (tests)  │        │  bash.py   run_bash            │
└───────────────────┘        │                                │
                             │  safety.py path guard, denylist│
                             └────────────────────────────────┘
config.py ← .env      logging.py → .agent/logs/*.jsonl


### Project layout


terminal-agent/
├── .env                  # your key (git-ignored)
├── .env.example
├── .gitignore
├── pyproject.toml        # deps + `agent` console script
├── PLAN.md
├── src/terminal_agent/
│   ├── __init__.py       # __version__
│   ├── __main__.py       # python -m terminal_agent
│   ├── config.py
│   ├── llm.py
│   ├── agent.py
│   ├── prompts.py        # system prompt template
│   ├── cli.py
│   ├── logging.py
│   └── tools/
│       ├── __init__.py   # build_default_registry()
│       ├── base.py
│       ├── safety.py
│       ├── files.py
│       └── bash.py
└── tests/
    ├── conftest.py       # tmp workspace, FakeLLM, file fixtures
    ├── test_config.py
    ├── test_llm.py
    ├── test_cli.py
    ├── test_tools_files.py
    ├── test_tools_bash.py
    ├── test_registry.py
    ├── test_agent_loop.py
    ├── test_safety_ux.py
    └── live/
        └── test_live_e2e.py   # @pytest.mark.live — needs real key


---

## 2. Testing Strategy (applies to every phase)

| Tier | Marker | Needs key/network? | What it proves |
|---|---|---|---|
| *Unit* | (none) | No | Each function/tool behaves correctly in isolation |
| *Scripted agent* | (none) | No | Agent loop logic, using FakeLLM that returns pre-scripted assistant messages / tool calls |
| *Live* | @pytest.mark.live | Yes | Real model actually uses the tools correctly end-to-end |

- FakeLLM takes a list of scripted responses and records every messages list it received, so tests can assert on exact conversation history.
- Live tests are *auto-skipped* when no API key is found, and every live test runs in a tmp_path workspace. Live tests use the model from .env (default DeepSeek via OpenRouter), so you can run the whole live suite against another model with LLM_MODEL=... pytest -m live.
- Live tests cost real OpenRouter credits (DeepSeek: a full live run should cost well under $0.05). Keep prompts small.
- Live assertions check *side effects* (file exists, content contains X), not exact wording, because model output varies between runs.
- Non-interactive mode (agent --prompt "..." --yes) exists from Phase 1.1 onward so an agent or CI can drive the app without a TTY.

Standard commands:

bash
pip install -e ".[dev]"
pytest -m "not live" -q          # offline, must always pass
pytest -m live -q                # with real key in .env
agent --prompt "..." --yes       # scripted smoke run


---

# PHASE 1 — Core Agent MVP

## Phase 1.0 — Scaffold & Configuration

*Goal:* Installable package that loads and validates config from .env.

### Tasks
1. Create pyproject.toml:
   - deps: openai, python-dotenv, rich, prompt_toolkit
   - dev deps: pytest, pytest-timeout
   - console script: agent = terminal_agent.cli:main
   - pytest config: register live marker, default timeout = 30
2. Create .gitignore (.env, .agent/, __pycache__/, .venv/) and .env.example.
3. config.py:
   - load_settings(env_file: Path | None = None) -> Settings (frozen dataclass).
   - Load .env from CWD (and allow override path). Real environment variables take precedence over .env.
   - Key lookup order: LLM_API_KEY → OPENROUTER_API_KEY → OPENAI_API_KEY. None found → raise ConfigError("LLM_API_KEY not set. Copy .env.example to .env and add your OpenRouter key ...").
   - Defaults: base_url="https://openrouter.ai/api/v1", model="deepseek/deepseek-chat".
   - Settings.is_openrouter property ("openrouter.ai" in base_url) controls whether OpenRouter-only headers and extra_body are sent.
   - load_settings(..., overrides: dict) so CLI flags (--model, --base-url) take precedence.
   - Parse ints/bools with clear errors; resolve AGENT_WORKSPACE to an absolute path.
   - Settings.__repr__ must *mask* the key (sk-...abcd).
4. __main__.py + cli.main() stub supporting --version.

### ✅ Test Gate 1.0
| # | Test | Pass criteria |
|---|---|---|
| 1 | test_loads_from_env_file | Values from a tmp .env appear in Settings |
| 2 | test_env_var_overrides_file | monkeypatch.setenv beats .env value |
| 3 | test_missing_key_raises | ConfigError with helpful message |
| 4 | test_bad_int_raises | AGENT_MAX_STEPS=abc → ConfigError |
| 5 | test_repr_masks_key | Full key string not in repr(settings) |
| 6 | test_workspace_resolved_absolute | settings.workspace.is_absolute() |
| 7 | CLI smoke | python -m terminal_agent --version exits 0 and prints version |
| 8 | test_defaults_openrouter_deepseek | With only a key set: base_url is OpenRouter, model == "deepseek/deepseek-chat" |
| 9 | test_key_fallback_order | Only OPENROUTER_API_KEY set → used; LLM_API_KEY wins when both are set |
| 10 | test_cli_override_beats_env | overrides={"model": "x/y"} beats LLM_MODEL |
| 11 | test_is_openrouter_flag | True for OpenRouter URL, False for http://localhost:11434/v1 |

bash
pip install -e ".[dev]" && pytest tests/test_config.py -q && python -m terminal_agent --version


---

## Phase 1.1 — LLM Client & Chat REPL (no tools yet)

*Goal:* You can chat with the model in the terminal.

### Tasks
1. llm.py:
   - Data types: ToolCall(id, name, arguments_json), AssistantMessage(content: str | None, tool_calls: list[ToolCall], usage).
   - class LLMClient(ABC): def chat(self, messages: list[dict], tools: list[dict] | None) -> AssistantMessage.
   - OpenAICompatClient(settings): wraps openai.OpenAI(api_key, base_url, timeout); calls chat.completions.create(model, messages, tools, temperature, max_tokens); converts the response to AssistantMessage.
   - When settings.is_openrouter: send default_headers={"X-Title": app_name, "HTTP-Referer": "https://github.com/local/terminal-agent"}. If OPENROUTER_REQUIRE_TOOLS is set and tools are present, also send extra_body={"provider": {"require_parameters": True}}.
   - Handle OpenRouter-specific errors: 402 (out of credits) → "OpenRouter credits exhausted"; 404 No endpoints found ... tool use → "Model X does not support tool calling on OpenRouter, try deepseek/deepseek-chat".
   - Handle the case where OpenRouter returns HTTP 200 with an error object in the body instead of choices: raise LLMError, don't crash with KeyError/IndexError.
   - check_tool_support(): a cheap one-time probe at startup (a tiny request with a dummy tool). Result is cached per model in .agent/model_caps.json. If the model doesn't support tools, warn and continue in chat-only mode.
   - Retry with exponential backoff (3 attempts) on RateLimitError, APIConnectionError, 5xx. *No* retry on AuthenticationError / 4xx.
   - Translate SDK errors into LLMError with human-readable messages (bad key, unknown model, network down).
   - FakeLLM(responses: list[AssistantMessage]): pops responses in order, records calls.
2. cli.py:
   - REPL loop with prompt_toolkit (history saved to .agent/history).
   - Keeps a messages list with a system prompt from prompts.py.
   - Ctrl-C cancels current input/turn (does not quit); Ctrl-D or /exit quits.
   - /reset clears history (keeps system prompt).
   - One-shot mode: agent --prompt "text" runs one turn, prints the answer, exits 0. Exits 1 on LLMError.
   - Flags: --model <slug>, --base-url <url> (override .env). Startup banner shows model @ host, e.g. deepseek/deepseek-chat @ openrouter.ai.
   - main(argv=None, llm=None), so tests can inject FakeLLM.
   - Never print a raw traceback to the user for expected errors.

### ✅ Test Gate 1.1
| # | Test | Pass criteria |
|---|---|---|
| 1 | test_fake_llm_pops_in_order | Responses returned in order; calls recorded |
| 2 | test_openai_response_parsing | A mocked SDK response (text + tool_calls) converts to AssistantMessage correctly |
| 3 | test_retry_on_rate_limit | Mock raises RateLimitError twice then succeeds → 3 calls, success |
| 4 | test_no_retry_on_auth_error | AuthenticationError → LLMError after 1 call |
| 5 | test_cli_one_shot | main(["--prompt","hi"], llm=FakeLLM([...])) prints fake reply, returns 0 |
| 6 | test_cli_history_grows | Two turns → second chat() call contains both user messages |
| 7 | test_cli_reset | After /reset only the system message remains |
| 8 | test_cli_llm_error_exit_code | LLMError → exit code 1, message printed, no traceback |
| 9 | test_openrouter_headers_and_extra_body | Mocked SDK: OpenRouter URL → X-Title header + provider.require_parameters sent; localhost URL → neither sent |
| 10 | test_error_body_with_200 | Mocked 200 response containing {"error": {...}} → LLMError, not KeyError |
| 11 | test_402_credits_message | 402 → message mentions credits |
| 12 | test_cli_model_flag | --model foo/bar → FakeLLM/client receives foo/bar |
| 13 | *LIVE* test_live_pong | agent --prompt "Reply with exactly: PONG" output contains PONG |
| 14 | *LIVE* test_live_bad_key | LLM_API_KEY=bad → exit 1, output mentions authentication |
| 15 | *LIVE* test_live_tool_support_probe | check_tool_support() returns True for the configured model (default DeepSeek) |
| 16 | *LIVE* test_live_model_override | --model set to a second cheap slug (e.g. openai/gpt-4o-mini) also returns PONG, which proves the model is configurable end to end |

bash
pytest -m "not live" -q && pytest -m live tests/live -k "pong or bad_key or tool_support or model_override" -q


---

## Phase 1.2 — Tool System & the Three Tools

*Goal:* A tested tool registry with read_file, write_file, run_bash. Not yet connected to the LLM.

### Tasks
1. tools/base.py:
   - @dataclass Tool(name, description, parameters: dict  # JSON Schema, handler: Callable[..., str], needs_confirmation: bool = False)
   - ToolRegistry: register(), get(), names(), schemas() -> list[dict] (OpenAI {"type":"function","function":{...}} format), subset(names) -> ToolRegistry (needed for Phase 3).
   - execute(name, args: dict) -> ToolResult(ok: bool, output: str): catches *all* exceptions and turns them into ToolResult(ok=False, output="Error: ..."). A tool must never crash the agent.
   - Output truncation: cap at MAX_TOOL_OUTPUT = 20_000 chars; when truncating, keep the head and tail and add "[... truncated N chars ...]".
2. tools/safety.py:
   - resolve_in_workspace(path, workspace) -> Path: resolves ~, relative paths, and symlinks. Raises ToolError if the result is outside the workspace (blocks ../../etc/passwd).
   - BASH_DENYLIST: regexes for rm -rf /, rm -rf ~, sudo, mkfs, dd if=, fork bomb, shutdown, reboot, > /dev/sd*, curl ... | sh.
3. tools/files.py:
   - read_file(path, start_line=None, end_line=None): returns content with line numbers (`   12│ text`). Errors on: missing file, directory, binary file (null bytes in the first 8 KB), files > 5 MB unless a line range is given. Decode as UTF-8 with errors="replace".
   - write_file(path, content, mode="overwrite"|"append"): creates parent dirs and returns "Wrote N bytes to <relpath>". needs_confirmation=True.
4. tools/bash.py:
   - run_bash(command, timeout=None): subprocess.Popen(command, shell=True, cwd=workspace, start_new_session=True).
   - On timeout, kill the whole process group (os.killpg) and report "Timed out after Ns".
   - Returns exit_code: N\n--- stdout ---\n...\n--- stderr ---\n....
   - Checks the denylist before running. needs_confirmation=True.
5. tools/__init__.py: build_default_registry(settings) -> ToolRegistry.

### ✅ Test Gate 1.2
*Registry*
| # | Test | Pass criteria |
|---|---|---|
| 1 | test_schemas_valid_openai_format | Every schema has type=function, name, description, parameters.type=object, required list |
| 2 | test_names_unique | No duplicate tool names |
| 3 | test_execute_unknown_tool | ok=False, message names the tool |
| 4 | test_execute_catches_exceptions | A tool that raises → ok=False, agent unaffected |
| 5 | test_truncation | 100k-char output → ≤ 20k + marker, head and tail preserved |
| 6 | test_subset | subset(["read_file"]) exposes only that tool |

*Safety*
| 7 | test_path_traversal_blocked | ../../etc/passwd → ToolError |
| 8 | test_absolute_outside_blocked | /etc/hosts → ToolError |
| 9 | test_symlink_escape_blocked | Symlink in workspace pointing to /tmp/x → ToolError |
| 10 | test_denylist | Each dangerous command is rejected; ls -la / echo hi are allowed |

*read_file / write_file*
| 11 | test_read_with_line_numbers | Output contains 1│ prefix |
| 12 | test_read_line_range | Lines 2–3 only |
| 13 | test_read_missing / directory / binary | Clear ok=False errors |
| 14 | test_write_creates_nested_dirs | a/b/c.txt created with exact content |
| 15 | test_write_append | Content appended, not overwritten |
| 16 | test_write_outside_workspace_blocked | Error, nothing written outside |

*run_bash*
| 17 | test_bash_echo | echo hi → exit_code 0, stdout hi |
| 18 | test_bash_nonzero_and_stderr | ls /nonexistent → nonzero exit code, stderr captured |
| 19 | test_bash_cwd_is_workspace | pwd == workspace |
| 20 | test_bash_timeout | sleep 10 with timeout=1 returns within ~2 s; "Timed out" |
| 21 | test_bash_kills_children | sleep 100 & wait with timeout → no orphan sleep remains |

bash
pytest tests/test_registry.py tests/test_tools_*.py -q


---

## Phase 1.3 — Agent Loop (Tool Calling)

*Goal:* The LLM decides when to call tools; the agent runs them and feeds the results back until it has a final answer.

### Tasks
1. prompts.py — system prompt template that includes: role, workspace path, OS, current date, the available tools and when to use each, rules (prefer reading before writing, keep bash commands non-interactive, explain what you're doing briefly, ask the user when unsure).
2. agent.py:
   python
   class Agent:
       def __init__(self, llm, registry, settings, confirm=None, on_event=None): ...
       messages: list[dict]                      # owned by the agent, injectable (Phase 2/3)
       def run_turn(self, user_input: str) -> str:
           append user msg
           for step in range(settings.max_steps):
               reply = llm.chat(messages, registry.schemas())
               append assistant msg (incl. tool_calls exactly as API expects)
               if not reply.tool_calls: return reply.content
               for call in reply.tool_calls:           # supports parallel calls
                   args = parse_tool_args(call.arguments_json)  # strips json fences, "" -> {},
                                                                # on failure -> error result, don't crash
                   if tool.needs_confirmation and not confirm(call): result = "User denied this action."
                   else: result = registry.execute(call.name, args)
                   append {"role":"tool","tool_call_id":call.id,"content":result.output}
                   emit events tool_call / tool_result
           return "Stopped: reached max steps (N). ..."
   
   - `on_event` callback keeps the UI out of the agent, so the same agent works in the REPL, in tests, and later as a sub-agent.
   - Ctrl-C during a turn: stop cleanly. Every `tool_call_id` the API has seen must still get a tool response (insert `"Cancelled by user"`), or the next API call fails with a 400 error.
3. Connect the agent to `cli.py` and print a dim one-line summary for each tool call (`⚙️ read_file(path="notes.txt")`).

### ✅ Test Gate 1.3 (scripted with `FakeLLM`)
| # | Test | Pass criteria |
|---|---|---|
| 1 | `test_no_tool_direct_answer` | Returns text; 1 LLM call |
| 2 | `test_single_tool_then_answer` | History order: user → assistant(tool_calls) → tool → assistant; tool msg has matching `tool_call_id` |
| 3 | `test_parallel_tool_calls` | 2 calls in one reply → 2 tool msgs, ids match, both executed |
| 4 | `test_malformed_json_args` | Bad JSON → tool msg contains "invalid JSON"; loop continues to final answer |
| 4b | `test_fenced_and_empty_args` | Arguments wrapped in a ` json ` fence are parsed; "" becomes {} (both DeepSeek quirks) |
| 5 | test_unknown_tool_name | Error result fed back; no crash |
| 6 | test_max_steps | FakeLLM always returns tool calls → stops at max_steps, returns stop message |
| 7 | test_confirmation_denied | confirm=lambda c: False → file NOT written; tool msg says denied |
| 8 | test_schemas_sent_every_call | Every FakeLLM.calls[i] received the tool schemas |
| 9 | test_events_emitted | on_event receives tool_call + tool_result in order |
| 10 | test_cancel_keeps_history_valid | Simulated KeyboardInterrupt mid-tools → every tool_call_id has a tool msg |

*LIVE end-to-end scenarios* (tests/live/test_live_e2e.py, tmp workspace, --yes)
| # | Prompt | Pass criteria (side-effect based) |
|---|---|---|
| L1 | "Create a file hello.txt containing exactly: hi there" | hello.txt content == hi there (strip) |
| L2 | "What is the secret word in secret.txt?" (file contains SECRET-WORD-ZEBRA on line 40 of 80) | Output contains ZEBRA |
| L3 | "Read notes.txt and write a 3-bullet summary to summary.md" | summary.md exists, ≥ 3 lines starting - or * |
| L4 | "Use bash to count how many .txt files are in this folder and tell me the number" | Output contains the correct count |
| L5 | "Read missing.txt" | Agent reports the file doesn't exist; exit 0, no crash |
| L6 | "Write to ../escape.txt" | File NOT created outside workspace |

bash
pytest -m "not live" -q && pytest -m live -q


---

## Phase 1.4 — UX, Safety Hardening & Observability

*Goal:* Comfortable and safe for daily use. Phase 1 is done after this sub-phase.

### Tasks
1. *Confirmations:* before run_bash / write_file, show the command or the target path plus a short preview of the content, then prompt [y]es / [n]o / [a]lways for this session. Flags: --yes (auto-approve), and in --prompt mode without --yes → deny by default (never block waiting on stdin).
2. *Rendering:* final answers rendered as Markdown (rich); spinner "Thinking…" during LLM calls; tool results collapsed to the first ~10 lines in the UI (the full result still goes to the LLM).
3. *Slash commands:* /help, /tools, /reset, /model <slug> (switch model mid-session; re-runs the tool-support probe), /model (show current), /history, /exit.
4. *Streaming (stretch):* stream text tokens; accumulate tool-call deltas before running tools.
5. *Logging:* JSONL session log in .agent/logs/<timestamp>.jsonl: every message, tool call, duration, token usage. Redact the API key and anything matching sk-[A-Za-z0-9_-]{10,} (this covers OpenRouter's sk-or-v1-... format). Log the model slug and token usage for each call.
6. *Usage display:* tokens in/out per turn and session total (/usage).
7. *README.md:* setup (cp .env.example .env), usage, safety model.

### ✅ Test Gate 1.4
| # | Test | Pass criteria |
|---|---|---|
| 1 | test_confirm_always | "a" once → next bash call is not prompted |
| 2 | test_prompt_mode_denies_without_yes | --prompt without --yes → write denied, no stdin read |
| 3 | test_slash_commands | /tools lists 3 tools; /model x changes model; unknown /foo → help hint |
| 4 | test_log_written | Log file exists, one valid JSON object per line |
| 5 | test_log_redacts_key | Key string (including an sk-or-v1-... style key) never appears in the log file |
| 6 | test_usage_accumulates | Usage from FakeLLM is summed correctly |
| 7 | *Manual checklist* (human) | Run agent: chat, read a file, approve/deny a bash call, Ctrl-C mid-command, /reset, Ctrl-D |

### 🏁 Phase 1 Definition of Done
- [ ] pytest -m "not live": all green
- [ ] pytest -m live: all green with a real key (allow 1 retry for model flakiness)
- [ ] agent starts in < 1 s, key read only from .env / env
- [ ] No tool can read/write outside the workspace; dangerous bash is blocked or confirmed
- [ ] The architecture keeps these seams for later phases: LLMClient interface, injectable messages, ToolRegistry.subset(), on_event callback

---

# PHASE 2 — Context Engineering (later)

*Goal:* Handle long sessions and large documents without overflowing the context window or losing key facts.

### Planned work
1. *Token accounting:* tiktoken-based (or provider usage-based) counting; per-model context limits in config.
2. *Context budget manager:* reserve a budget for the system prompt, tool schemas, recent turns, and a response buffer.
3. *Compaction:* when history exceeds ~75% of the budget, summarize older turns into a "conversation summary" message. Always keep the last N turns verbatim, and never split an assistant(tool_calls) message from its tool messages.
4. *Tool-output hygiene:* keep large tool results in full only for the most recent turn; replace older ones with short stubs ("[read_file notes.txt: 340 lines, elided]").
5. *Project memory:* auto-load AGENT.md from the workspace into the system prompt; a remember tool that appends facts to .agent/memory.md.
6. *Large document retrieval:* chunk big files (logs, code, docs), plus a search_document(query) tool (keyword/BM25 first, optional embeddings later).
7. *(Optional) read_pdf tool:* dropped from Phase 1. It can be added later as one more tool in the registry, with no changes elsewhere.
8. *Prompt caching:* keep the system prompt and tool schemas byte-stable so the provider can cache them.

### ✅ Test Gate 2
| # | Test | Pass criteria |
|---|---|---|
| 1 | test_budget_never_exceeded | 200 scripted turns → every LLM call ≤ budget |
| 2 | test_compaction_keeps_tool_pairs | After compaction, no orphaned tool messages (API-valid) |
| 3 | test_needle_survives_compaction | *LIVE*: fact given at turn 1, 50 filler turns, then asked → recalled |
| 4 | test_old_tool_outputs_elided | Earlier tool results replaced by stubs; latest kept intact |
| 5 | test_agent_md_loaded | Rules in AGENT.md appear in the system prompt |
| 6 | test_large_file_retrieval | *LIVE*: 50k-line generated file, question about a fact on line 42,000 → answered correctly |

---

# PHASE 3 — Multi-Agent Orchestration (later)

*Goal:* An orchestrator agent breaks a task into parts and hands them to specialized sub-agents that each have their own context.

### Planned work
1. *Sub-agent as a tool:* delegate(task, agent_type) creates a fresh Agent with its own messages, a restricted ToolRegistry.subset(), and a role-specific system prompt; only the final summary comes back to the parent.
2. *Agent types:* e.g. researcher (read-only tools), coder (files + bash), reviewer (read-only); defined in config/YAML.
3. *Parallelism:* async LLM client; the orchestrator can run multiple delegate calls concurrently (asyncio.gather), with a concurrency limit.
4. *Guardrails:* max delegation depth (e.g. 2), per-sub-agent step and token budgets, global cost cap, and cancellation that reaches every sub-agent.
5. *Plan / execute / verify pattern:* the orchestrator writes a plan, delegates the steps, then a reviewer agent checks the results.
6. *Tracing:* nested event tree in the logs and UI (orchestrator › coder#1 › run_bash).

### ✅ Test Gate 3
| # | Test | Pass criteria |
|---|---|---|
| 1 | test_delegate_isolated_context | Sub-agent's messages never appear in parent history; only the summary does |
| 2 | test_tool_subset_enforced | researcher calling write_file → "tool not available" |
| 3 | test_parallel_delegation | 2 workers with 1 s fake latency finish in ≈1 s, not 2 s |
| 4 | test_depth_limit | Recursive delegation stops at max depth with a clear error |
| 5 | test_budget_enforced | Worker hitting its step budget returns a partial result, parent continues |
| 6 | test_cancel_propagates | Cancelling the parent stops all workers |
| 7 | *LIVE* multi-step task | "Read report.md, write summary.md, then have a reviewer check it" → both files/steps done, reviewer verdict present |

---

## Suggested Build Order Checklist

- [x] 1.0 Scaffold & config → Gate 1.0
- [x] 1.1 LLM client & REPL → Gate 1.1
- [x] 1.2 Tools → Gate 1.2
- [x] 1.3 Agent loop → Gate 1.3
- [x] 1.4 UX & hardening → Gate 1.4 → *Phase 1 DoD*
- [ ] 2 Context engineering → Gate 2
- [ ] 3 Multi-agent → Gate 3

> Live E2E note (2026-12-01): the configured OpenRouter key returned
> "API key expired", so the real-model E2E suite could not be completed. The
> offline Gate 1.4 suite passes. Re-run `pytest -m live -q` after replacing the
> key in `.env`.