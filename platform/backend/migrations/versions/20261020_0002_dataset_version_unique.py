"""enforce immutable dataset versions

Revision ID: 20261020_0002
Revises: 20261020_0001
"""
from typing import Sequence, Union

from alembic import op

revision: str = "20261020_0002"
down_revision: Union[str, Sequence[str], None] = "20261020_0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_index(
        "ux_dataset_versions_dataset_version",
        "dataset_versions",
        ["dataset_id", "version"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ux_dataset_versions_dataset_version", table_name="dataset_versions")
