# terminal-agent

A terminal-based AI agent that reads its LLM API key from `.env`, chats with you
in the terminal, and can act on your machine through tools: read file, write
file, and run bash.

## Quick start

```bash
cp .env.example .env
# put your OpenRouter key in .env
pip install -e ".[dev]"
agent --prompt "Reply with exactly: PONG"
```

## Development

```bash
pytest -m "not live" -q
pytest -m live -q
```
