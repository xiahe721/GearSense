"""Deterministic analysis shared by the UI and assistant tooling.

Nothing here calls a model: the same numbers the pages show are the numbers an
assistant would quote. Adding insight means adding a rule or a field here, not
another code path in a route.
"""

from app.insights import next as next_steps
from app.insights.dataset import dataset_card
from app.insights.run import run_card

__all__ = ["dataset_card", "next_steps", "run_card"]