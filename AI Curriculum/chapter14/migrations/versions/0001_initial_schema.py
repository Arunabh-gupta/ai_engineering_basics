"""Create initial Chapter 13 persistence schema.

Revision ID: 0001_initial_schema
Revises:
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "0001_initial_schema"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


request_status = postgresql.ENUM(
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "PARTIAL",
    name="request_status",
)
request_status_column = postgresql.ENUM(
    "PENDING",
    "RUNNING",
    "COMPLETED",
    "FAILED",
    "PARTIAL",
    name="request_status",
    create_type=False,
)


def upgrade() -> None:
    request_status.create(op.get_bind(), checkfirst=True)

    op.create_table(
        "analysis_requests",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("document_id", sa.String(length=255), nullable=False),
        sa.Column("status", request_status_column, nullable=False, server_default="PENDING"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_analysis_requests_document_id", "analysis_requests", ["document_id"])
    op.create_index("ix_analysis_requests_status", "analysis_requests", ["status"])

    op.create_table(
        "analysis_records",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("request_id", sa.String(length=36), nullable=False, unique=True),
        sa.Column("summary", sa.Text()),
        sa.Column("classification_category", sa.String(length=100)),
        sa.Column("classification_confidence", sa.Float()),
        sa.Column("keywords", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("entities", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
        sa.Column("time_taken", sa.Float()),
        sa.ForeignKeyConstraint(["request_id"], ["analysis_requests.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_analysis_records_request_id", "analysis_records", ["request_id"])

    op.create_table(
        "analysis_errors",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("request_id", sa.String(length=36), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("operation", sa.String(length=100), nullable=False),
        sa.ForeignKeyConstraint(["request_id"], ["analysis_requests.id"], ondelete="CASCADE"),
    )
    op.create_index("ix_analysis_errors_request_id", "analysis_errors", ["request_id"])


def downgrade() -> None:
    op.drop_index("ix_analysis_errors_request_id", table_name="analysis_errors")
    op.drop_table("analysis_errors")
    op.drop_index("ix_analysis_records_request_id", table_name="analysis_records")
    op.drop_table("analysis_records")
    op.drop_index("ix_analysis_requests_status", table_name="analysis_requests")
    op.drop_index("ix_analysis_requests_document_id", table_name="analysis_requests")
    op.drop_table("analysis_requests")
    request_status.drop(op.get_bind(), checkfirst=True)
