# Eidetic

[![PyPI version](https://img.shields.io/pypi/v/eidetic-ai)](https://pypi.org/project/eidetic-ai/)
[![Python versions](https://img.shields.io/pypi/pyversions/eidetic-ai)](https://pypi.org/project/eidetic-ai/)
[![License](https://img.shields.io/github/license/phraakture/eidetic)](LICENSE)

Production-grade long-term memory for AI conversations. Extracts semantic facts
and episodic bubbles from conversation turns, stores them in FAISS with SQLite
persistence.

```python
import asyncio
from eidetic import configure, Memory

configure(openai_api_key="sk-...")

async def main():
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

asyncio.run(main())
```

## Install

```bash
pip install eidetic-ai
```

## API

### `configure(**kwargs)`

Set global config. Accepts the same keys as `EIDETIC_*` env vars (without the
prefix). Falls back to environment variables if not called.

### `Memory`

| Method | Description |
|--------|-------------|
| `add(messages, conversation_id)` | Extract semantic facts + bubbles from a user/assistant turn |
| `search(query, conversation_id, limit=10)` | Vector similarity search |
| `update(memory_id, text)` | Replace text and re-embed |
| `delete(memory_id)` | Soft-delete |

### `create_table()`

Idempotent — call once on first run.

## Config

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
| `EIDETIC_MAX_CONNECTIONS_PER_BUBBLE` | `5` | Max links per bubble |

## Architecture

```mermaid
%%{init: {'theme': 'dark', 'themeVariables': { 'primaryColor': '#1e1e2e', 'primaryTextColor': '#cdd6f4', 'primaryBorderColor': '#89b4fa', 'lineColor': '#89b4fa', 'secondaryColor': '#313244', 'tertiaryColor': '#45475a', 'fontSize': '14px'}}}%%

flowchart LR
    api["Memory.add / .search"]

    subgraph svc["MemoryService"]
        ex["Extractor<br/>(LLM)"]
        tc["ToolClassifier<br/>(LLM)"]
        bc["BubbleCreator"]
        cf["ConnectionFinder<br/>(FAISS)"]
        be["BubbleExpirer"]
        ss["SummaryService<br/>(LLM)"]
    end

    llm["LLM Provider<br/>OpenAI / OpenRouter"]
    emb["Embedding Provider<br/>text-embedding-3-small"]
    faiss[("FAISS<br/>vector index")]
    sqlite[("SQLite<br/>(or PostgreSQL)")]

    api --> svc
    ex --> llm
    tc --> llm
    ss --> llm
    ex --> emb
    bc --> emb
    bc --> cf
    cf --> faiss
    svc --> faiss
    svc --> sqlite

    style api fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px
    style svc fill:#181825,stroke:#89b4fa,stroke-width:2px
    style ex fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px
    style tc fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px
    style bc fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px
    style cf fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px
    style be fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px
    style ss fill:#1e1e2e,stroke:#89b4fa,stroke-width:2px
    style llm fill:#1e1e2e,stroke:#f9e2af,stroke-width:2px
    style emb fill:#1e1e2e,stroke:#f9e2af,stroke-width:2px
    style faiss fill:#1e1e2e,stroke:#a6e3a1,stroke-width:2px
    style sqlite fill:#1e1e2e,stroke:#a6e3a1,stroke-width:2px
```

**Semantic facts** are stable long-term truths (name, preferences, skills). The
classifier deduplicates and detects contradictions: "loves Python" → "hates
Python" triggers REPLACE.

**Bubbles** are time-bound moments (active problems, deadlines, current tasks).
They auto-link to related semantic facts via FAISS similarity and expire after
a configurable TTL.

## Development

```bash
uv sync --extra dev
uv run ruff check src/ tests/
uv run mypy src/
uv run pytest -v
```

## License

MIT
