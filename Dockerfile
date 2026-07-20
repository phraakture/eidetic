# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder

RUN pip install --no-cache-dir uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --no-dev --extra server --frozen

COPY src/ src/
RUN uv sync --no-dev --extra server --frozen

# ------------------------------------------------------------------
FROM python:3.12-slim

RUN groupadd -r eidetic && useradd -r -g eidetic eidetic

COPY --from=builder /app /app
WORKDIR /app

ENV PATH="/app/.venv/bin:$PATH" \
    EIDETIC_DATABASE_URL="sqlite+aiosqlite:////data/eidetic.db" \
    PYTHONUNBUFFERED=1

RUN mkdir -p /data && chown eidetic:eidetic /data

EXPOSE 8000

USER eidetic
ENTRYPOINT ["eidetic", "serve", "--host", "0.0.0.0"]
