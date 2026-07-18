from __future__ import annotations

import enum
from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from eidetic.db.base import Base


class MemoryType(enum.StrEnum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"


class Memory(Base):
    """A stored memory fact or episodic bubble.

    Semantic facts are stable long-term truths about a user. Episodic bubbles
    are time-bound moments with optional connections to other memories.
    """

    __tablename__ = "memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("conversations.id", ondelete="CASCADE"),
        nullable=False,
    )
    memory_text: Mapped[str] = mapped_column(Text, nullable=False)
    memory_type: Mapped[MemoryType] = mapped_column(
        Enum(MemoryType),
        nullable=False,
        default=MemoryType.SEMANTIC,
    )
    category: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # Embedding stored as JSON for cross-DB portability.
    # PostgreSQL deployments can swap this for pgvector's Vector column later.
    embedding: Mapped[list[float] | None] = mapped_column(JSON, nullable=True)
    memory_metadata: Mapped[dict[str, object] | None] = mapped_column(JSON, nullable=True)

    # Episodic-only fields
    occurred_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    session_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    importance: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    is_episodic: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("0"),
    )

    # Lifecycle
    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
        server_default=text("1"),
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
    )

    conversation = relationship("Conversation", back_populates="memories")

    def __repr__(self) -> str:
        return (
            f"Memory(id={self.id!r}, conversation_id={self.conversation_id!r}, "
            f"type={self.memory_type!r}, active={self.is_active!r})"
        )
