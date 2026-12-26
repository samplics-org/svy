# src/svy/imputation/base.py
from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Sequence

from svy.core.imputed import (
    DETACH,
    DeclaredMethod,
    ImputationMethod,
    Imputed,
    check_records,
    forget_dependents,
    make_record,
)
from svy.core.types import RNGLike, WhereArg
from svy.errors import Code, DataError, DataWarning
from svy.errors._api import guided_getattr
from svy.utils.experimental import experimental
from svy.wrangling.columns import remove_columns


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
        method: DeclaredMethod | None = None,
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
            pattern in which ``{}`` stands for the 1-based imputation number
            (wherever it appears in the column name, e.g. ``"PV{}MATH"`` or
            ``"PVLIT{}"``), or an explicit list of column names. The numbers of
            a pattern must run from 1 without a gap. Variables used together are
            matched by position, first with first, so they need as many
            imputations.
        method : str, optional
            How the values were imputed: ``"plausible_values"`` (alias ``"pv"``),
            ``"regression"``, ``"hotdeck"``, ``"knn"`` (k-nearest-neighbour donor),
            ``"pmm"`` (predictive mean matching),
            ``"chained_equations"`` (aliases ``"mice"``, ``"fcs"``) or ``"other"``.
            Case- and separator-insensitive. Kept in ``records``; it does not
            change the estimates.
        y_flag : str, optional
            The name of the column that is true (or 1) on the rows where ``y``
            was imputed. The imputations must agree on the other rows. Kept in
            ``records``; it does not change the estimates.

        Examples
        --------
        >>> sample = sample.imputation.declare("math", y_imputed="PV{}MATH")  # doctest: +SKIP
        >>> sample = sample.imputation.declare("literacy", y_imputed="PVLIT{}", method="pv")  # doctest: +SKIP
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
    def detach(
        self,
        y: str | Sequence[str] | None = None,
        *,
        inplace: bool = False,
    ) -> Sample:
        """Stop treating one, several or all variables as imputed, keeping their columns.

        Removes the imputation record(s) from the sample without deleting any
        data columns (only svy's internal draw column is cleaned up). Analyses
        then treat ``y`` as an ordinary column again.

        Parameters
        ----------
        y : str or sequence of str, optional
            Imputed variable name(s) to detach. ``None`` detaches every imputed
            variable on the sample.
        inplace : bool
            Adopt the change on this Sample instead of returning a new one.

        Examples
        --------
        >>> plain = sample.imputation.detach("income")  # doctest: +SKIP
        >>> plain = sample.imputation.detach()  # doctest: +SKIP
        """
        records = self._sample._imputation
        if y is None:
            names = [r.y for r in records]
        elif isinstance(y, str):
            if not y:
                raise DataError.invalid_type(
                    where=DETACH,
                    param="y",
                    got=y,
                    expected="a variable name, a sequence of names, or None",
                )
            names = [y]
        elif isinstance(y, Sequence) and not isinstance(y, (bytes, bytearray)):
            if not all(isinstance(v, str) and v for v in y):
                raise DataError.invalid_type(
                    where=DETACH,
                    param="y",
                    got=y,
                    expected="a variable name, a sequence of names, or None",
                )
            names = list(dict.fromkeys(y))
        else:
            raise DataError.invalid_type(
                where=DETACH,
                param="y",
                got=y,
                expected="a variable name, a sequence of names, or None",
            )

        known = {r.y for r in records}
        missing = [n for n in names if n not in known]
        if missing:
            if not known:
                raise DataError.ValueError(
                    title="Variable is not imputed",
                    detail=f"{', '.join(map(repr, missing))} is not an imputed variable; "
                    "this sample has no imputed variables.",
                    code=Code.INVALID_CHOICE,
                    where=DETACH,
                    param="y",
                    got=missing[0] if len(missing) == 1 else missing,
                )
            raise DataError.invalid_choice(
                where=DETACH,
                param="y",
                got=missing[0] if len(missing) == 1 else missing,
                allowed=[r.y for r in records],
            )

        target = self._sample if inplace else self._sample._fork()
        if not names:
            return target

        gone = set(names)
        # Any svy-imputed variable built from a detached variable can no longer re-impute from it.
        extra: list[str] = []
        for r in target._imputation:
            if r.y not in gone and r.by_svy and gone & {*r._inputs}:
                gone.add(r.y)
                extra.append(r.y)

        draws = [
            r.draw
            for r in target._imputation
            if r.y in gone and r.draw is not None and r.draw in target._data.columns
        ]
        target._imputation = tuple(r for r in target._imputation if r.y not in gone)
        if draws:
            remove_columns(target, draws, inplace=True)
        if extra:
            target.warn(
                DataWarning(
                    code=Code.IMPUTATION_FORGOTTEN,
                    title="Imputed variable forgotten",
                    detail=f"{', '.join(map(repr, extra))} {'was' if len(extra) == 1 else 'were'} "
                    f"imputed from {', '.join(map(repr, names))}, which was detached.",
                    where=DETACH,
                    got=extra,
                    hint=f"Impute {extra[0]!r} again if needed.",
                )
            )
        return target

    @experimental
    def impute(
        self,
        y: str,
        *,
        method: ImputationMethod,
        x: Feature | Sequence[Feature] | None = None,
        cells: str | Sequence[str] | None = None,
        add_residual: bool | None = None,
        n_donors: int | None = None,
        n_imputations: int = 1,
        where: WhereArg = None,
        y_imputed: str | None = None,
        y_flag: str | None = None,
        rng: RNGLike = None,
        on_existing: Literal["error", "warn", "ignore"] = "warn",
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
        * With one imputation and ``method="taylor"``, ``sample.estimation``,
          ``sample.categorical`` and ``sample.glm`` add to the linearization what
          each respondent changes in the values imputed from it (Fay 1991; Shao
          and Steel 1999).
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
            ``"knn"``: k-nearest-neighbour donor imputation. Matches each missing
            row to the ``n_donors`` respondents of the cell closest on standardized
            ``x`` (Euclidean distance) and draws one proportional to weight; works
            for numeric and categorical variables alike. With one imputation,
            variance estimation requires bootstrap, BRR or SDR replicate weights.
            With several imputations, each draw resamples the cell's respondents
            with replacement (Approximate Bayesian Bootstrap) so the neighbour
            pool varies across imputations.
            ``"pmm"``: predictive mean matching (Little 1988). A regression on ``x``
            predicts ``y`` for every row, and the value comes from one of the
            respondents of the cell with the closest predictions, so it never gives
            a value that nobody reported. It keeps the distribution too, and needs
            several imputations. Where few respondents have such predictions, the
            closest ones are further away, which can bias means and slopes.
            Case- and separator-insensitive; common aliases such as ``"hot_deck"``,
            ``"k_nn"``, ``"k_nearest_neighbor"`` and ``"predictive_mean_matching"``
            are accepted.
        x : str, svy.Cat, svy.Cross or a sequence of them, optional
            The predictors of a regression, ``"knn"`` or ``"pmm"``, written as in
            ``sample.glm``, or the one variable, zero or more, of a ratio.
        cells : str or sequence of str, optional
            Variables whose combinations define the imputation cells. Each cell
            is imputed on its own.
        add_residual : bool, optional
            For a regression: add to each prediction the residual of a respondent
            of the cell, drawn as in a hot deck, which keeps the spread of ``y``.
            Several imputations always have it; one has it only when this is true.
        n_donors : int, optional
            For ``"knn"`` and ``"pmm"``: how many of the closest respondents to draw
            from, with probability proportional to weight (5 by default). Those tied
            with the last one count too. Pass ``n_donors=1`` for deterministic
            1-nearest-neighbour matching. More give steadier values, but less
            similar ones.
        n_imputations : int
            How many times to impute, except with a mean or a ratio. Each time
            the respondents count with other random weights, so the imputations
            also differ by the uncertainty of the model. Five is common; more give
            steadier standard errors.
        where : optional
            Impute, and take respondents, only among these rows: for instance
            those the question was asked of.
        y_imputed, y_flag : str, optional
            Names for the created columns, by default ``<y>_imp`` and ``<y>_flag``.
            With ``n_imputations > 1``, the default is ``<y>_imp1``, ``<y>_imp2``,
            and so on; pass a pattern containing ``{}`` wherever the 1-based
            imputation number should go (e.g. ``"PV{}MATH"``, ``"inc_{}_imp"``, or
            ``"income_reg{}"``).
        rng : int or numpy Generator, optional
            The random numbers of a hot deck, of ``"knn"``, of ``"pmm"`` or of a
            random regression.
        on_existing : {"error", "warn", "ignore"}
            What to do when ``y`` already has an imputation record on the sample
            (finding ``IMPUTATION_REPLACED``): ``"warn"`` (default) replaces it
            and warns, ``"error"`` refuses, and ``"ignore"`` replaces silently.
            Unrelated existing columns always raise ``OUTPUT_COLUMN_EXISTS``.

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
        ...     "income",
        ...     method="pmm",
        ...     x=["age", svy.Cat("region")],
        ...     n_imputations=5,
        ...     y_imputed="PV{}INC",
        ...     rng=1,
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
            on_existing=on_existing,
        )
        return self._sample._adopt(out) if inplace else out
