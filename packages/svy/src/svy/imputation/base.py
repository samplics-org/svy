# src/svy/imputation/base.py
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from svy.core.imputed import ImputationMethod, Imputed, check_records, make_record
from svy.errors._api import guided_getattr
from svy.utils.experimental import experimental


if TYPE_CHECKING:
    from svy.core.sample import Sample


class Imputation:
    """The sample's imputed variables."""

    __getattr__ = guided_getattr("Imputation", "sample.imputation")

    def __init__(self, sample: Sample) -> None:
        self._sample = sample

    @property
    def records(self) -> tuple[Imputed, ...]:
        """One record per imputed variable: its name, its columns and how it was imputed."""
        return self._sample._imputation

    @experimental
    def declare(
        self,
        y: str,
        *,
        y_imputed: str | Sequence[str],
        method: ImputationMethod | None = None,
        y_flag: str | None = None,
        inplace: bool = False,
    ) -> Sample:
        """Tell svy which columns hold the imputations of a variable.

        For data that arrive imputed: plausible values, or a file with several
        completed versions of a variable. Nothing is computed. ``sample.estimation``,
        ``sample.glm`` and ``sample.categorical`` then take the name as any
        variable: svy runs the analysis once per imputation and combines the
        results with Rubin's rules, so the standard errors include the
        uncertainty of the imputation.

        Parameters
        ----------
        y : str
            The name to analyze it under. It may be an existing column only when
            that is the incomplete variable: null where values were imputed, and
            equal to every imputation elsewhere. Declaring a name again replaces
            its columns.
        y_imputed : str or sequence of str
            Where the imputations are, one column each and at least two: a
            pattern in which ``{}`` stands for the imputation number, or a list.
            The numbers of a pattern must run from 1 without a gap. Variables used
            together are matched by position, first with first, so
            they need as many imputations.
        method : str, optional
            How the values were imputed: ``"plausible_values"``,
            ``"regression"``, ``"hotdeck"``, ``"pmm"`` (predictive mean matching),
            ``"chained_equations"`` or ``"other"``. Kept in ``records``; it does
            not change the estimates.
        y_flag : str, optional
            The name of the column that is true (or 1) on the rows where ``y``
            was imputed. The imputations must agree on the other rows. Kept in
            ``records``; it does not change the estimates.

        Examples
        --------
        >>> sample = sample.imputation.declare("math", y_imputed="PV{}MATH")  # doctest: +SKIP
        >>> sample.estimation.mean("math", by="country")  # doctest: +SKIP
        >>> sample.imputation.declare("sex", y_imputed=["sex_a", "sex_b"])  # doctest: +SKIP
        """
        data = self._sample._without_bookkeeping(self._sample._data)
        record = make_record(y, y_imputed, method, y_flag, available=data.columns)
        check_records([record], data)
        target = self._sample if inplace else self._sample._fork()
        kept = tuple(r for r in target._imputation if r.y != y)
        target._imputation = (*kept, record)
        return target
