# svy/viz/__init__.py
"""Charts of svy's results, drawn with matplotlib (``pip install "svy[viz]"``).

A chart draws the numbers a result holds and computes none of its own.
"""

from .base import Viz
from .functions import allocations, estimates, likert, reliability, set_options, trend


__all__ = ["Viz", "allocations", "estimates", "likert", "reliability", "set_options", "trend"]
