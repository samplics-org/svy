# svy/viz/__init__.py
"""Charts of svy's results, drawn with matplotlib (``pip install "svy[viz]"``).

A chart draws the numbers a result holds and computes none of its own.
"""

from .functions import estimates, likert, reliability


__all__ = ["estimates", "likert", "reliability"]
