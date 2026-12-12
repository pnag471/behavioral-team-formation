"""add formation_runs

Revision ID: 5b2d8e41c7a9
Revises: 3c1e9a7b5d20
Create Date: 2026-12-10 00:00:00.000000

One row per POST /teams/generate: the fully resolved request (profile, weights,
floor policy, every optional-pass config) and the partition it produced. The
team view reads the floor policy from it, and the model-off re-score re-runs
formation with exactly this request to check the teams reproduce.
"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = '5b2d8e41c7a9'
down_revision: Union[str, Sequence[str], None] = '3c1e9a7b5d20'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        'formation_runs',
        sa.Column('id', sa.String(), nullable=False),
        sa.Column('formation_mode', sa.String(), nullable=False),
        sa.Column('profile', sa.String(), nullable=False),
        sa.Column('floor_policy', sa.String(), nullable=False),
        sa.Column('request_json', sa.JSON(), nullable=False),
        sa.Column('teams_json', sa.JSON(), nullable=False),
        sa.Column('floor_ok', sa.String(), nullable=False),
        sa.Column('floor_violations', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint('id'),
    )


def downgrade() -> None:
    op.drop_table('formation_runs')
