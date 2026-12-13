from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from sqlalchemy import DateTime, Enum, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class JobRequestStatus(StrEnum):
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    PARTIAL = "PARTIAL"


class JobRequest(Base):
    __tablename__ = "job_requests"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    status: Mapped[JobRequestStatus] = mapped_column(
        Enum(JobRequestStatus, name="job_request_status"),
        default=JobRequestStatus.QUEUED,
        nullable=False,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    analysis_result_record: Mapped[AnalysisRecord | None] = relationship(
        back_populates="job_request",
        uselist=False,
        cascade="all, delete-orphan",
    )
    errors: Mapped[list[AnalysisError]] = relationship(
        back_populates="job_request",
        cascade="all, delete-orphan",
    )


class AnalysisRecord(Base):
    __tablename__ = "analysis_records"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    request_id: Mapped[str] = mapped_column(
        ForeignKey("job_requests.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )
    summary: Mapped[str | None] = mapped_column(Text)
    classification_category: Mapped[str | None] = mapped_column(String(100))
    classification_confidence: Mapped[float | None] = mapped_column(Float)
    keywords: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    entities: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    time_taken: Mapped[float | None] = mapped_column(Float)

    job_request: Mapped[JobRequest] = relationship(back_populates="analysis_result_record")


class AnalysisError(Base):
    __tablename__ = "analysis_errors"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    request_id: Mapped[str] = mapped_column(
        ForeignKey("job_requests.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    message: Mapped[str] = mapped_column(Text, nullable=False)
    operation: Mapped[str] = mapped_column(String(100), nullable=False)

    job_request: Mapped[JobRequest] = relationship(back_populates="errors")
