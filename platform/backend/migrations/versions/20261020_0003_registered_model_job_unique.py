"""allow at most one registered model per training job

Revision ID: 20261020_0003
Revises: 20261020_0002
"""
from typing import Sequence, Union

from alembic import op

revision: str = "20261020_0003"
down_revision: Union[str, Sequence[str], None] = "20261020_0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "ux_registered_models_job_id",
        "registered_models",
        ["job_id"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ux_registered_models_job_id", table_name="registered_models")
