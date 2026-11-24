"""add indexed segment rows for dataset browsing

Revision ID: 20261125_0005
Revises: 20261111_0004
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261125_0005"
down_revision: Union[str, Sequence[str], None] = "20261111_0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "dataset_segments",
        sa.Column("id", sa.String(length=200), nullable=False),
        sa.Column("version_id", sa.String(length=64), nullable=False),
        sa.Column("file", sa.String(length=500), nullable=False),
        sa.Column("cls", sa.String(length=500), nullable=False),
        sa.Column("cls_cn", sa.String(length=500), nullable=False),
        sa.Column("labels", sa.Text(), nullable=False),
        sa.Column("start", sa.Integer(), nullable=False),
        sa.Column("length", sa.Integer(), nullable=False),
        sa.Column("group_id", sa.String(length=500), nullable=False),
        sa.Column("sample_rate_hz", sa.Float(), nullable=False),
        sa.Column("split", sa.String(length=32), nullable=False),
        sa.Column("meta_json", sa.JSON(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_dataset_segments_version_id", "dataset_segments", ["version_id"])
    op.create_index("ix_dataset_segments_file", "dataset_segments", ["file"])
    op.create_index("ix_dataset_segments_cls", "dataset_segments", ["cls"])
    op.create_index("ix_dataset_segments_group_id", "dataset_segments", ["group_id"])
    op.create_index("ix_dataset_segments_split", "dataset_segments", ["split"])


def downgrade() -> None:
    op.drop_table("dataset_segments")
