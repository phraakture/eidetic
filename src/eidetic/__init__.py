"""Eidetic — production-grade long-term memory for AI conversations.

Quick start::

    from eidetic import configure, Memory

    configure(openai_api_key="sk-...")
    memory = Memory()

    await memory.add(
        messages=[
            {"role": "user", "content": "Hi, I'm Alice"},
            {"role": "assistant", "content": "Nice to meet you!"},
        ],
        conversation_id=1,
    )

    results = await memory.search(query="Who is the user?", conversation_id=1)
"""

from eidetic._api import Memory, configure, create_table

__all__ = ["configure", "Memory", "create_table"]
