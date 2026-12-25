# src/svy/imputation/base.py
from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

from svy.core.imputed import (
    ImputationMethod,
    Imputed,
    ImputerMethod,
    check_records,
    forget_dependents,
    make_record,
)
from svy.core.types import RNGLike, WhereArg
from svy.errors._api import guided_getattr
from svy.utils.experimental import experimental


if TYPE_CHECKING:
    from svy.core.sample import Sample
    from svy.core.terms import Feature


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
            ``"regression"``, ``"hotdeck"``, ``"nn"`` (nearest-neighbour donor),
            ``"pmm"`` (predictive mean matching),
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
        if any(r.y == y for r in target._imputation):
            forget_dependents(target, y)
        kept = tuple(r for r in target._imputation if r.y != y)
        target._imputation = (*kept, record)
        return target

    @experimental
    def impute(
        self,
        y: str,
        *,
        method: ImputerMethod,
        x: Feature | Sequence[Feature] | None = None,
        cells: str | Sequence[str] | None = None,
        add_residual: bool | None = None,
        n_donors: int | None = None,
        n_imputations: int = 1,
        where: WhereArg = None,
        y_imputed: str | None = None,
        y_flag: str | None = None,
        rng: RNGLike = None,
        inplace: bool = False,
    ) -> Sample:
        """Impute the missing values of a variable from the rows that have it.

        ``y`` stays as it is. The sample gains the completed values, one column
        per imputation, a column that flags the imputed rows, and a record of how
        they were imputed. The analyses then take the name ``y``, and their
        standard errors include the uncertainty of the imputation:

        * With one imputation and ``method="replication"``, ``sample.estimation``,
          ``sample.glm`` and ``sample.categorical`` impute again under each
          replicate weight.
        * With one imputation and ``method="taylor"``, ``sample.estimation`` adds to
          the linearization what each respondent changes in the values imputed from
          it (Fay 1991; Shao and Steel 1999). A mean, a ratio or a regression gives
          means, totals, ratios, covariances and correlations; a hot deck gives
          every estimate, also when the variable is in ``by=`` or ``where=``.
        * With several, they take it with or without replicate weights. They run
          once per imputation and combine the results with Rubin's rules.

        Everything is weighted by the design's weight, so impute once the weights
        are final.

        Rubin's rules rely on the model of the imputation. When values are alike
        within PSUs and neither ``x`` nor ``cells`` accounts for it, their standard
        errors are too small; for domains the model leaves out, they are too large.
        One imputation allows for both.

        Parameters
        ----------
        y : str
            The variable to impute, null where it is missing. Imputing it again
            replaces the earlier imputation.
        method : str
            ``"mean"``: the mean of the cell.
            ``"ratio"``: ``x`` times the ratio of the total of ``y`` to that of
            ``x`` in the cell.
            ``"regression"``: the prediction of a linear regression on ``x``,
            fitted in each cell.
            ``"hotdeck"``: the value of a respondent of the cell, drawn with
            probability proportional to its weight. It works for any type of
            variable and keeps the distribution: a mean, a ratio or a prediction
            gives good means and totals, but too few extreme values.
            ``"nn"``: k-nearest-neighbour donor imputation. Matches each missing
            row to the ``n_donors`` respondents of the cell closest on standardized
            ``x`` (Euclidean distance) and draws one proportional to weight; works
            for numeric and categorical variables alike.
            ``"pmm"``: predictive mean matching (Little 1988). A regression on ``x``
            predicts ``y`` for every row, and the value comes from one of the
            respondents of the cell with the closest predictions, so it never gives
            a value that nobody reported. It keeps the distribution too, and needs
            several imputations. Where few respondents have such predictions, the
            closest ones are further away, which can bias means and slopes.
        x : str, svy.Cat, svy.Cross or a sequence of them, optional
            The predictors of a regression, ``"nn"`` or ``"pmm"``, written as in
            ``sample.glm``, or the one variable, zero or more, of a ratio.
        cells : str or sequence of str, optional
            Variables whose combinations define the imputation cells. Each cell
            is imputed on its own.
        add_residual : bool, optional
            For a regression: add to each prediction the residual of a respondent
            of the cell, drawn as in a hot deck, which keeps the spread of ``y``.
            Several imputations always have it; one has it only when this is true.
        n_donors : int, optional
            For ``"nn"`` and ``"pmm"``: how many of the closest respondents to draw
            from, with probability proportional to weight (5 by default for ``"pmm"``
            and for ``"nn"`` with several imputations; 1 by default for ``"nn"`` with
            one imputation). Those tied with the last one count too. More give
            steadier values, but less similar ones.
        n_imputations : int
            How many times to impute, except with a mean or a ratio. Each time
            the respondents count with other random weights, so the imputations
            also differ by the uncertainty of the model. Five is common; more give
            steadier standard errors.
        where : optional
            Impute, and take respondents, only among these rows: for instance
            those the question was asked of.
        y_imputed, y_flag : str, optional
            The names of the new columns, by default ``y`` followed by ``_imp``
            and by ``_flag``. Several imputations are numbered from 1, by default
            ``_imp1``, ``_imp2``, and so on; ``{}`` stands for the number in a name
            of your own.
        rng : int or numpy Generator, optional
            The random numbers of a hot deck, of ``"pmm"`` or of a random regression.

        Variables in ``x`` and ``cells`` need a value on every row. One that is
        missing on some can be imputed first, with as many imputations; its
        completed values are then used, the first with the first and so on.

        Examples
        --------
        >>> sample = sample.imputation.impute(
        ...     "income", method="hotdeck", cells=["region", "sex"], rng=1
        ... )  # doctest: +SKIP
        >>> sample.estimation.mean("income", by="region")  # doctest: +SKIP
        >>> sample = sample.weighting.create_bs_wgts(500, rng=2)  # doctest: +SKIP
        >>> sample.glm.continuous("income", x=["age"], method="replication")  # doctest: +SKIP
        >>> sample = sample.imputation.impute(
        ...     "income", method="hotdeck", cells=["region", "sex"], n_imputations=5, rng=1
        ... )  # doctest: +SKIP
        >>> sample.glm.continuous("income", x=["age"])  # doctest: +SKIP
        """
        from svy.imputation._create import imputed

        out = imputed(
            self._sample,
            y,
            method=method,
            x=x,
            cells=cells,
            add_residual=add_residual,
            n_donors=n_donors,
            n_imputations=n_imputations,
            where=where,
            y_imputed=y_imputed,
            y_flag=y_flag,
            rng=rng,
        )
        return self._sample._adopt(out) if inplace else out
