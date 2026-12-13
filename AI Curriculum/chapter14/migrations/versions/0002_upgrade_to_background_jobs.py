"""Upgrade Chapter 13 requests to Chapter 14 background jobs.

Revision ID: 0002_upgrade_to_background_jobs
Revises: 0001_initial_schema
"""

from typing import Sequence, Union

from alembic import op


revision: str = "0002_upgrade_to_background_jobs"
down_revision: Union[str, Sequence[str], None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # Preserve existing request and result rows while changing the names used
    # by the Chapter 14 job worker.
    op.rename_table("analysis_requests", "job_requests")

    op.execute("ALTER INDEX ix_analysis_requests_document_id RENAME TO ix_job_requests_document_id")
    op.execute("ALTER INDEX ix_analysis_requests_status RENAME TO ix_job_requests_status")

    op.execute("ALTER TYPE request_status RENAME VALUE 'PENDING' TO 'QUEUED'")
    op.execute("ALTER TYPE request_status RENAME TO job_request_status")


def downgrade() -> None:
    op.execute("ALTER TYPE job_request_status RENAME TO request_status")
    op.execute("ALTER TYPE request_status RENAME VALUE 'QUEUED' TO 'PENDING'")

    op.execute("ALTER INDEX ix_job_requests_document_id RENAME TO ix_analysis_requests_document_id")
    op.execute("ALTER INDEX ix_job_requests_status RENAME TO ix_analysis_requests_status")
    op.rename_table("job_requests", "analysis_requests")
