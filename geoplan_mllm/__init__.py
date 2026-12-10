"""Anatomy-grounded GeoPlan-MLLM independent planner lineage."""

from .config import load_config

__version__ = "1.0.0"
LINEAGE_KIND = "independent_grounded_planner"

__all__ = ["LINEAGE_KIND", "load_config"]
