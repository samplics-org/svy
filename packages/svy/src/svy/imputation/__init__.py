# src/svy/imputation/__init__.py
"""Imputed variables: ``sample.imputation`` records them, and the estimates account for them."""

from svy.core.imputed import Imputed
from svy.imputation.base import Imputation


__all__ = ["Imputation", "Imputed"]
