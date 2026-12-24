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
        columns: str | Sequence[str],
        method: ImputationMethod | None = None,
        flag: str | None = None,
        inplace: bool = False,
    ) -> Sample:
        """Tell svy which columns hold the imputations of a variable.

        For data that arrive imputed: plausible values, or a file with several
        completed versions of a variable. Nothing is computed. Estimates then
        use the name as any variable, in ``y``, ``by`` or ``where``: svy runs
        the estimate once per imputation and combines the results with Rubin's
        rules, so the standard errors include the uncertainty of the imputation.

        Parameters
        ----------
        y : str
            The name to analyze it under. It may be an existing column only when
            that is the incomplete variable: null where values were imputed, and
            equal to every imputation elsewhere. Declaring a name again replaces
            its columns.
        columns : str or sequence of str
            One column per imputation, at least two: a pattern in which ``{}``
            stands for the imputation number, or a list. The numbers of a pattern
            must run from 1 without a gap. Variables used together in an estimate
            are matched by position, first with first, so they need as many
            imputations.
        method : str, optional
            How the values were imputed: ``"plausible_values"``,
            ``"regression"``, ``"hotdeck"``, ``"pmm"`` (predictive mean matching),
            ``"chained_equations"`` or ``"other"``. Kept in ``records``; it does
            not change the estimates.
        flag : str, optional
            The name of the column that is true (or 1) on the rows where ``y``
            was imputed. The imputations must agree on the other rows. Kept in
            ``records``; it does not change the estimates.

        Examples
        --------
        >>> sample = sample.imputation.declare("math", columns="PV{}MATH")  # doctest: +SKIP
        >>> sample.estimation.mean("math", by="country")  # doctest: +SKIP
        >>> sample.imputation.declare("sex", columns=["sex_a", "sex_b"])  # doctest: +SKIP
        """
        data = self._sample._without_bookkeeping(self._sample._data)
        record = make_record(y, columns, method, flag, available=data.columns)
        check_records([record], data)
        target = self._sample if inplace else self._sample._fork()
        kept = tuple(r for r in target._imputation if r.y != y)
        target._imputation = (*kept, record)
        return target
