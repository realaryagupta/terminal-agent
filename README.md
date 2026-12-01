# terminal-agent

A terminal-based AI agent that reads its LLM API key from `.env`, chats with you
in the terminal, and can act on your machine through tools:

- `read_file` — read a workspace file with line numbers
- `write_file` — create or append to a workspace file
- `run_bash` — run a shell command in the workspace

The agent uses the OpenAI-compatible Chat Completions API. By default it talks to
OpenRouter with `deepseek/deepseek-chat`; change `LLM_BASE_URL` and `LLM_MODEL` to
use OpenAI, Groq, Ollama, vLLM, or any other compatible endpoint.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env
# edit .env and set LLM_API_KEY

agent --prompt "Reply with exactly: PONG"
```

Or start the interactive REPL:

```bash
agent
```

The startup banner and prompt show the agent name in blue, plus the model, host,
and the workspace it will act on:

```text
╭──────────────────────────────────────────╮
│  smrt agent v0.1.0                       │
│  deepseek/deepseek-chat @ openrouter.ai  │
│  workspace: my-project  (/path/to/it)    │
╰──────────────────────────────────────────╯
smrt agent (my-project) ❯
```

## Use it in any folder

`agent` acts on the **current working directory** by default, so `cd` into any
project and run it there. Two things make that work:

1. The command is on your `PATH`.
2. The API key can be found. `.env` is looked up in this order:
   1. `$AGENT_ENV_FILE` (when set)
   2. `./.env` in the folder you run from
   3. the terminal-agent checkout's `.env`
   4. `~/.config/smrt-agent/.env`

So you can keep one key in the checkout's `.env` and still run `agent` in any
folder. Real environment variables always override these.

Install the command globally with one of:

```bash
# Option A: pipx (recommended)
pipx install --editable "/path/to/terminal agent"

# Option B: symlink the bundled launcher onto your PATH
ln -sf "$(pwd)/bin/agent" /usr/local/bin/agent
# or, without sudo:
mkdir -p ~/.local/bin && ln -sf "$(pwd)/bin/agent" ~/.local/bin/agent
```

Then, from anywhere:

```bash
cd ~/some/other/project
agent --prompt "List the files here and summarize the repo" --yes
```

To use a per-user key instead of the checkout's, create
`~/.config/smrt-agent/.env`:

```bash
mkdir -p ~/.config/smrt-agent
cp .env.example ~/.config/smrt-agent/.env
# edit ~/.config/smrt-agent/.env
```

## Configuration

Settings are loaded from `.env`. Real environment variables take precedence over
`.env`, and CLI flags take precedence over both. When run outside the checkout,
`.env` is discovered from the current directory, then the checkout, then
`~/.config/smrt-agent/.env` (see "Use it in any folder").

| Setting | Default | Purpose |
|---|---|---|
| `LLM_API_KEY` | required | API key. Falls back to `OPENROUTER_API_KEY`, then `OPENAI_API_KEY` |
| `LLM_BASE_URL` | `https://openrouter.ai/api/v1` | OpenAI-compatible endpoint |
| `LLM_MODEL` | `deepseek/deepseek-chat` | Model slug |
| `LLM_TEMPERATURE` | `0.2` | Sampling temperature |
| `LLM_MAX_TOKENS` | `4096` | Maximum tokens per response |
| `LLM_TIMEOUT` | `120` | Request timeout in seconds |
| `OPENROUTER_APP_NAME` | `terminal-agent` | Sent as `X-Title` to OpenRouter |
| `OPENROUTER_REQUIRE_TOOLS` | `true` | Route only to providers that honour tool parameters |
| `AGENT_NAME` | `smrt agent` | Name shown in the banner and prompt |
| `AGENT_ENV_FILE` | unset | Force a specific `.env` path (disables discovery) |
| `AGENT_MAX_STEPS` | `20` | Maximum tool-call iterations per turn |
| `AGENT_BASH_TIMEOUT` | `60` | Default bash timeout in seconds |
| `AGENT_WORKSPACE` | `.` | Root directory tools may touch (defaults to your current folder) |
| `AGENT_AUTO_APPROVE` | `false` | Skip confirmation prompts (dangerous) |

## CLI

```bash
agent --version
agent --prompt "Create a hello.txt file" --yes
agent --model openai/gpt-4o-mini --prompt "Reply with PONG"
agent --base-url http://localhost:11434/v1 --model llama3.2
```

Flags:

- `--prompt TEXT` — run one turn and exit
- `--yes` — auto-approve tool calls in one-shot mode
- `--model SLUG` — override the configured model
- `--base-url URL` — override the configured endpoint
- `--workspace PATH` — override the workspace root
- `--version` — print the version

## REPL commands

| Command | Description |
|---|---|
| `/help` | Show commands |
| `/reset` | Clear conversation history (keeps the system prompt) |
| `/model [SLUG]` | Show or change the model |
| `/workspace [PATH]` | Show or change the workspace (`/cd` alias) |
| `/tools` | List available tools |
| `/history` | Show conversation history |
| `/usage` | Show token usage |
| `/exit` | Quit |

`Ctrl-C` cancels the current input or turn; `Ctrl-D` exits.

### Working on another folder mid-session

If you started `agent` in the wrong folder, switch without restarting:

```text
smrt agent (terminal agent) ❯ /workspace /Users/aryagupta/Desktop/fun-project/calculator
Workspace set to /Users/aryagupta/Desktop/fun-project/calculator
Tools now operate there. Use /reset to clear old paths from the conversation.
smrt agent (calculator) ❯
```

The prompt label updates to the new folder. `/cd` is an alias.

## Safety

- File tools resolve paths inside `AGENT_WORKSPACE` and reject traversal,
  absolute paths outside the workspace, and symlink escapes.
- `write_file` and `run_bash` require confirmation in the REPL.
- `--yes` / `AGENT_AUTO_APPROVE=true` auto-approves; use with care.
- Bash commands are checked against a denylist for destructive patterns
  (`rm -rf /`, `sudo`, `mkfs`, `dd if=`, fork bombs, shutdown/reboot,
  raw device writes, and `curl ... | sh`).
- Every tool call is logged to `.agent/logs/*.jsonl` with API keys redacted.

## Tests

```bash
pytest -m "not live" -q      # offline suite
pytest -m live -q            # requires a valid key in .env
```

Live tests are automatically skipped when no key is configured. They use a
temporary workspace and assert on side effects rather than exact wording.

## Project layout

```text
bin/agent           # launcher that works from any directory
src/terminal_agent/
├── config.py       # .env discovery, loading and validation
├── llm.py          # OpenAI-compatible client + FakeLLM
├── agent.py        # tool-calling loop
├── prompts.py      # system prompt
├── cli.py          # REPL, one-shot mode, confirmations, slash commands
├── logging.py      # JSONL session logs with redaction
└── tools/
    ├── base.py     # Tool, ToolRegistry, ToolResult
    ├── safety.py   # path guard and bash denylist
    ├── files.py    # read_file / write_file
    └── bash.py     # run_bash
```

## For AI agents

If you are an AI agent picking this project up, read `AGENT.md` first. It
describes the architecture, the seams kept for later phases, the testing
strategy, and the concrete plan for context engineering (Phase 2) and
multi-agent orchestration (Phase 3).

## License

MIT
