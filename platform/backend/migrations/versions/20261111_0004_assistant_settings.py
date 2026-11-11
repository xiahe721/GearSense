"""store assistant model configuration; the api key is encrypted

Revision ID: 20261111_0004
Revises: 20261020_0003
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20261111_0004"
down_revision: Union[str, Sequence[str], None] = "20261020_0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "assistant_settings",
        sa.Column("id", sa.String(length=32), primary_key=True),
        sa.Column("provider", sa.String(length=32), nullable=False, server_default="openai-compatible"),
        sa.Column("model", sa.String(length=120), nullable=False, server_default=""),
        sa.Column("base_url", sa.Text(), nullable=True),
        sa.Column("api_key_cipher", sa.Text(), nullable=True),
        sa.Column("api_key_label", sa.String(length=120), nullable=True),
        sa.Column("api_key_set_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_by", sa.String(length=64), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("assistant_settings")