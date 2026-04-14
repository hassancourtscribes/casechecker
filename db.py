from __future__ import annotations

import os
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Generator, List, Optional

from sqlalchemy import DateTime, ForeignKey, Integer, Text, create_engine, func, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship
from sqlalchemy.types import JSON, Boolean, Float, String


class Base(DeclarativeBase):
    pass


class AnalysisRunRecord(Base):
    __tablename__ = "analysis_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    vector_store_id: Mapped[str] = mapped_column(String(255))
    model_name: Mapped[str] = mapped_column(String(100))
    batch_size: Mapped[int] = mapped_column(Integer)
    context_window: Mapped[int] = mapped_column(Integer)
    max_utterances: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    utterances_total: Mapped[int] = mapped_column(Integer)
    utterances_analyzed: Mapped[int] = mapped_column(Integer)
    capped: Mapped[bool] = mapped_column(Boolean, default=False)
    contradiction_count: Mapped[int] = mapped_column(Integer, default=0)
    insufficient_evidence_count: Mapped[int] = mapped_column(Integer, default=0)
    analysis_duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    indexing_payload: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    batch_timings_payload: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    transcript_payload: Mapped[list] = mapped_column(JSON)
    results_payload: Mapped[list] = mapped_column(JSON)

    comments: Mapped[List["AnalysisCommentRecord"]] = relationship(
        back_populates="analysis_run",
        cascade="all, delete-orphan",
        order_by="AnalysisCommentRecord.created_at.desc()",
    )


class AnalysisCommentRecord(Base):
    __tablename__ = "analysis_comments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    analysis_run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("analysis_runs.id", ondelete="CASCADE"),
        index=True,
    )
    body: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    analysis_run: Mapped[AnalysisRunRecord] = relationship(back_populates="comments")


_engine: Engine | None = None


def get_database_url() -> Optional[str]:
    value = os.getenv("DATABASE_URL", "").strip()
    return value or None


def get_engine() -> Engine | None:
    global _engine
    database_url = get_database_url()
    if not database_url:
        return None
    if _engine is None:
        _engine = create_engine(database_url, future=True)
    return _engine


def init_db() -> bool:
    engine = get_engine()
    if engine is None:
        return False
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                ALTER TABLE analysis_runs
                ADD COLUMN IF NOT EXISTS analysis_duration_ms INTEGER,
                ADD COLUMN IF NOT EXISTS indexing_payload JSON,
                ADD COLUMN IF NOT EXISTS batch_timings_payload JSON
                """
            )
        )
    return True


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    engine = get_engine()
    if engine is None:
        raise RuntimeError("DATABASE_URL is not configured.")
    session = Session(engine)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def analysis_run_with_comments(session: Session, run_id: str) -> AnalysisRunRecord | None:
    stmt = select(AnalysisRunRecord).where(AnalysisRunRecord.id == run_id)
    return session.scalar(stmt)
