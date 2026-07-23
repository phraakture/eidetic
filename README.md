# Eidetic

[![PyPI version](https://img.shields.io/pypi/v/eidetic-ai)](https://pypi.org/project/eidetic-ai/)
[![Python versions](https://img.shields.io/pypi/pyversions/eidetic-ai)](https://pypi.org/project/eidetic-ai/)
[![CI](https://github.com/phraakture/eidetic/actions/workflows/ci.yml/badge.svg)](https://github.com/phraakture/eidetic/actions)
[![License](https://img.shields.io/github/license/phraakture/eidetic)](LICENSE)

Production-grade long-term memory for AI conversations. Extracts semantic facts
and episodic bubbles from conversation turns, stores them in FAISS with SQLite
persistence, and surfaces them via a Python API or FastAPI server.

## Install

```bash
pip install eidetic-ai

# extras:
pip install 'eidetic-ai[server]'   # FastAPI server
pip install 'eidetic-ai[postgres]' # PostgreSQL support
```

## Quickstart

```python
from eidetic import configure, Memory, create_table

configure(openai_api_key="sk-...")

await create_table()
memory = Memory()

await memory.add(
    messages=[
        {"role": "user", "content": "Hi, I'm Alice and I love Python"},
        {"role": "assistant", "content": "Great language!"},
    ],
    conversation_id=1,
)

results = await memory.search(query="What language does Alice like?", conversation_id=1)
for r in results["results"]:
    print(f"  [{r['type']}] {r['memory']} ({r['score']})")
```

## API

### `configure(**kwargs)`

Sets global config. Accepts the same keys as `EIDETIC_*` env vars (without the
prefix). Falls back to environment variables if not called.

### `Memory`

| Method | Description |
|--------|-------------|
| `add(messages, conversation_id)` | Extract semantic facts + bubbles from a user/assistant turn |
| `search(query, conversation_id, limit=10)` | Vector similarity search, scored `sim × importance × recency` |
| `update(memory_id, text)` | Replace text and re-embed an existing memory |
| `delete(memory_id)` | Soft-delete a memory |

### `create_table()`

Idempotent — creates all ORM tables. Call once on first run.

### Env vars

| Variable | Default | Description |
|---|---|---|
| `EIDETIC_OPENAI_API_KEY` | — | OpenAI API key |
| `EIDETIC_OPENROUTER_API_KEY` | — | OpenRouter API key |
| `EIDETIC_LLM_PROVIDER` | `openai` | `openai` or `openrouter` |
| `EIDETIC_LLM_MODEL` | `gpt-4o-mini` | Model for extraction/classification |
| `EIDETIC_EMBEDDING_MODEL` | `text-embedding-3-small` | Model for embeddings |
| `EIDETIC_DATABASE_URL` | `~/.eidetic/eidetic.db` | SQLAlchemy async DB URL |
| `EIDETIC_DEBUG` | `false` | Enable debug logging |
| `EIDETIC_BUBBLE_TTL_DAYS` | `30` | Bubble expiry (0 = never) |
| `EIDETIC_CONNECTION_THRESHOLD` | `0.6` | Min similarity for bubble links |
| `EIDETIC_MAX_CONNECTIONS_PER_BUBBLE` | `5` | Max bidirectional links per bubble |

## How it works

```
Messages → Extractor (LLM) → Classifier (LLM) → FAISS + DB
                │                    │
          Semantic facts        ADD / UPDATE / REPLACE / NOOP
          Episodic bubbles
                │
          Connection Finder → links bubbles to related facts
```

**Semantic facts** are stable, long-term truths about the user. The classifier
deduplicates and detects contradictions: "I love Python" → "I hate Python"
triggers a REPLACE.

**Bubbles** are time-bound moments (active problems, deadlines, current tasks).
They auto-link to related semantic facts via FAISS similarity and expire after
a configurable TTL.

## Chat example

```python
from openai import OpenAI
from eidetic import configure, Memory, create_table

configure(openrouter_api_key="sk-or-v1-...", llm_provider="openrouter")
chat = OpenAI(api_key="sk-or-v1-...", base_url="https://openrouter.ai/api/v1")
await create_table()
memory = Memory()


def respond(message: str, conv_id: int = 1) -> str:
    # 1. Retrieve relevant memories
    hits = memory.search(query=message, conversation_id=conv_id, limit=5)
    memories = "\n".join(f"- [{h['type']}] {h['memory']}" for h in hits["results"])

    # 2. Call LLM with memory context
    reply = chat.chat.completions.create(
        model="anthropic/claude-sonnet-4.5",
        messages=[
            {"role": "system", "content": f"User memories:\n{memories or 'None yet.'}"},
            {"role": "user", "content": message},
        ],
    ).choices[0].message.content

    # 3. Store new facts from this exchange
    memory.add(
        messages=[{"role": "user", "content": message}, {"role": "assistant", "content": reply}],
        conversation_id=conv_id,
    )
    return reply
```

## Server

```bash
pip install 'eidetic-ai[server]'
eidetic serve  # http://localhost:8000
```

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check |
| `POST /conversations` | Create conversation |
| `POST /memories` | Add memories from a turn |
| `GET /memories/search?q=&conv=` | Vector search |
| `PUT /memories/{id}` | Update memory text |
| `DELETE /memories/{id}` | Soft-delete |
| `POST /bubbles/expire` | Expire stale bubbles |

Full OpenAPI docs at `/docs`.

### Docker

```bash
docker compose up --build
```

## Development

```bash
uv sync --extra dev --extra server
uv run ruff check src/ tests/
uv run mypy src/
uv run pytest -v
```

## License

MIT
