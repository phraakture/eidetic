"""CLI entry point for Eidetic.

Usage::

    eidetic serve             # start the FastAPI server
    eidetic create-conversation
    eidetic add <conversation_id> <user_msg> <assistant_msg>
    eidetic search <conversation_id> <query>
    eidetic expire-bubbles [conversation_id]
"""

from __future__ import annotations

import argparse
import sys
from typing import NoReturn

from eidetic.config import EideticSettings
from eidetic.memory.factory import build_memory_service
from eidetic.memory.service import MemoryService
from eidetic.utils.log import configure_logging


def _build_service(debug: bool = False) -> MemoryService:
    settings = EideticSettings()
    settings.validate_required()
    configure_logging(debug=debug or settings.debug)
    return build_memory_service(settings)


async def _cmd_create_conversation(args: argparse.Namespace) -> None:
    svc = _build_service(args.debug)
    conv = await svc.create_conversation()
    print(conv.id)


async def _cmd_add(args: argparse.Namespace) -> None:
    svc = _build_service(args.debug)
    messages = [
        {"role": "user", "content": args.user_msg},
        {"role": "assistant", "content": args.assistant_msg},
    ]
    result = await svc.add(messages, conversation_id=args.conversation_id)
    print(f"semantic_actions={len(result.semantic_actions)}, bubbles={len(result.bubbles)}")
    for a in result.semantic_actions:
        print(f"  [{a.action}] text={a.text or ''!r} memory_id={a.memory_id} fallback={a.fallback}")
    for b in result.bubbles:
        print(f"  [BUBBLE] text={b.text!r} importance={b.importance}")


async def _cmd_search(args: argparse.Namespace) -> None:
    svc = _build_service(args.debug)
    result = await svc.search(args.query, conversation_id=args.conversation_id, limit=args.limit)
    print(f"total={result.total}")
    for hit in result.results:
        print(
            f"  id={hit.memory_id} score={hit.score} type={hit.type} "
            f"text={hit.memory[:80]!r} connections={hit.connections}"
        )


async def _cmd_expire(args: argparse.Namespace) -> None:
    svc = _build_service(args.debug)
    result = await svc.expire_bubbles(args.conversation_id)
    print(f"expired={result['expired_count']} conversation_id={result['conversation_id']}")


async def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    settings = EideticSettings()
    configure_logging(debug=args.debug or settings.debug)

    host = args.host or "127.0.0.1"
    port = args.port or 8000
    print(f"Eidetic API server listening on http://{host}:{port}")
    uvicorn.run(
        "eidetic.api:app",
        host=host,
        port=port,
        reload=args.reload,
        log_level="debug" if (args.debug or settings.debug) else "info",
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="eidetic", description="Eidetic memory system CLI")
    p.add_argument("--debug", action="store_true", help="enable debug logging")

    sub = p.add_subparsers(dest="command", required=True)

    # serve
    serve_p = sub.add_parser("serve", help="start the FastAPI HTTP server")
    serve_p.add_argument("--host", default="127.0.0.1", help="bind address (default 127.0.0.1)")
    serve_p.add_argument("--port", type=int, default=8000, help="bind port (default 8000)")
    serve_p.add_argument("--reload", action="store_true", help="enable auto-reload (dev only)")

    # create-conversation
    sub.add_parser("create-conversation", help="create a new conversation")

    # add
    add_p = sub.add_parser("add", help="add memories from a conversation turn")
    add_p.add_argument("conversation_id", type=int)
    add_p.add_argument("user_msg", help="the user's message")
    add_p.add_argument("assistant_msg", help="the assistant's reply")

    # search
    search_p = sub.add_parser("search", help="search memories")
    search_p.add_argument("conversation_id", type=int)
    search_p.add_argument("query", help="search query")
    search_p.add_argument("--limit", type=int, default=10, help="max results (default 10)")

    # expire-bubbles
    expire_p = sub.add_parser("expire-bubbles", help="run bubble TTL expiry")
    expire_p.add_argument("conversation_id", type=int, nargs="?", default=None)

    return p


async def _async_main(argv: list[str]) -> None:
    p = _parser()
    args = p.parse_args(argv)

    command_map = {
        "create-conversation": _cmd_create_conversation,
        "add": _cmd_add,
        "search": _cmd_search,
        "expire-bubbles": _cmd_expire,
        "serve": _cmd_serve,
    }
    handler = command_map.get(args.command)
    if handler is None:
        p.print_help()
        sys.exit(1)
    await handler(args)


def main(argv: list[str] | None = None) -> NoReturn:
    import asyncio

    asyncio.run(_async_main(argv or sys.argv[1:]))
    sys.exit(0)


if __name__ == "__main__":
    main()
