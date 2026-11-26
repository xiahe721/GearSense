"""align model metadata with the unique indexes created by migrations

Revision ID: 20261125_0006
Revises: 20261125_0005
"""
from typing import Sequence, Union

from alembic import op

revision: str = "20261125_0006"
down_revision: Union[str, Sequence[str], None] = "20261125_0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 0003 added the unique index; the initial non-unique lookup index is
    # redundant and only tended to make the two representations drift.
    op.drop_index("ix_registered_models_job_id", table_name="registered_models", if_exists=True)


def downgrade() -> None:
    op.create_index("ix_registered_models_job_id", "registered_models", ["job_id"], unique=False)
