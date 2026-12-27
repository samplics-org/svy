from __future__ import annotations

import ast
import difflib

from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal, overload

import msgspec
import numpy as np
import polars as pl

from rich import box
from rich.console import Group
from rich.table import Table
from rich.text import Text


# Mirrors svy.core.types.Number without importing svy, which is slow; it must stay a
# runtime binding because msgspec resolves field annotations when decoding.
Number = int | float

#: An area variance below this share of the sampling (unit level: total) variance counts as 0.
BOUNDARY_TOL = 1e-3


class FixedEffect(msgspec.Struct, frozen=True):
    """A single row in the fixed effects table."""

    term: str
    est: Number
    se: Number | None  # None, as the test and the interval, where the fit does not estimate it
    t_score: Number | None
    p_value: Number | None
    lci: Number | None
    uci: Number | None
    indicator: str | None = None  # multivariate: the outcome this coefficient belongs to
    time: Any = None

    def __str__(self) -> str:
        return (
            f"FixedEffect(term={self.term!r}, "
            f"est={self.est:.4f}, se={_cell(self.se, '.4f')}, "
            f"z={_cell(self.t_score, '.2f')}, p={_cell(self.p_value, '.4g')})"
        )


class VarianceComponent(msgspec.Struct, frozen=True):
    """One variance parameter: a variance, covariance or correlation of the random effects."""

    name: str  # e.g. area, residual, rho_spatial
    kind: Literal["variance", "covariance", "correlation"]
    est: Number
    se: Number | None = None  # None where the fit does not estimate it
    indicator: str | None = None
    time: Any = None

    def __str__(self) -> str:
        se = "" if self.se is None else f", se={self.se:.6g}"
        return f"VarianceComponent(name={self.name!r}, kind={self.kind}, est={self.est:.6g}{se})"


class SAEStats(msgspec.Struct, frozen=True):
    """Model-level statistics."""

    method: str
    n_obs: int
    n_areas: int
    log_likelihood: Number
    aic: Number
    bic: Number
    kic: Number
    # Hash of the response and sampling variances on the model scale, by area; equal
    # keys mean the likelihoods were evaluated on the same data.
    data_key: str | None = None

    def __str__(self) -> str:
        return (
            f"SAEStats(method={self.method}, "
            f"n_areas={self.n_areas}, n_obs={self.n_obs}, "
            f"logLik={self.log_likelihood:.4f})"
        )


class SAEPred(msgspec.Struct, frozen=True):
    """One area's prediction, with its MSE, CV and interval."""

    area: Any  # the caller's area id, in its own type
    pred: Number
    mse: Number | None  # None, as cv and the interval, where the fit does not estimate it
    cv: Number | None  # sqrt(mse)/pred, with the sign of pred; None when pred is 0
    lci: Number | None
    uci: Number | None
    indicator: str = "mean"
    in_sample: bool = True  # False: synthetic estimate, the area has no sample
    time: Any = None

    def __str__(self) -> str:
        return (
            f"SAEPred(area={self.area!r}, "
            f"pred={self.pred:.4f}, mse={_cell(self.mse, '.4f')}, "
            f"cv={_cell(self.cv, '.4f')})"
        )

    def to_dict(self) -> dict[str, object]:
        return {f: getattr(self, f) for f in self.__struct_fields__}


class AreaMatch(msgspec.Struct, frozen=True):
    """How the area keys of `data` and `pop_data` matched, and where covariates came from."""

    keys: list[str]
    n_data: int
    n_pop: int
    n_both: int
    n_out_of_sample: int
    from_data: list[str]
    from_pop: list[str]
    # In both frames; the `data` copy is the one used for sampled areas.
    shadowed: list[str]

    def __str__(self) -> str:
        lines = [
            f"Area keys ({', '.join(self.keys)}): data {self.n_data} rows, "
            f"pop_data {self.n_pop} rows, in both {self.n_both}, "
            f"out-of-sample {self.n_out_of_sample}",
        ]
        if self.from_pop:
            lines.append(
                f"Covariates from data: {', '.join(self.from_data) or '-'}; "
                f"from pop_data: {', '.join(self.from_pop)}"
            )
        if self.shadowed:
            lines.append(
                f"In both frames, data used for sampled areas: {', '.join(self.shadowed)}"
            )
        return "\n".join(lines)


_STEPWISE_CRITERIA = ("aic", "bic", "kic")
_BLOCKED_STEPWISE_ARGS = frozenset({"y", "x", "area"})
_REQUIRED_FIT_ARGS: dict[str, tuple[str, ...]] = {
    "eblup": ("pop_data",),
    "ebp": ("pop_data", "indicators"),
}


def _term_label(term: Any) -> str:
    return term if isinstance(term, str) else getattr(term, "name", str(term))


class Candidate(msgspec.Struct, frozen=True):
    """One model evaluated during stepwise selection."""

    id: str
    y: str
    terms: list[Any]  # as given in x: column names or Features
    n_params: int
    log_likelihood: float
    aic: float
    bic: float
    kic: float
    sigma_u2: float
    sigma_e2: float | None = None  # unit-level fits only
    rho: float | None = None  # SAR fits only
    max_vif: float | None = None
    step: int | None = None  # step on the winning path; None for off-path models
    change: str | None = None  # "+term", "-term" or "" on the winning path

    def __str__(self) -> str:
        rhs = " + ".join(_term_label(t) for t in self.terms) or "(intercept)"
        return (
            f"Candidate({self.id!r}: {self.y} ~ {rhs} | "
            f"AIC={self.aic:.4f}, BIC={self.bic:.4f}, KIC={self.kic:.4f}, k={self.n_params})"
        )


# dict=True: the calls kept for fh()/eblup()/ebp() are outside the fields, so never encoded.
class Stepwise(msgspec.Struct, dict=True):
    """Models evaluated by stepwise selection; call fh(), eblup() or ebp() to fit."""

    y: str
    criterion: Literal["aic", "bic", "kic"]
    direction: Literal["both", "forward", "backward"]
    start: list[str]
    n_areas: int
    models: list[Candidate]
    n_obs: int | None = None

    @property
    def path(self) -> list[Candidate]:
        """Winning models along the search path, in step order."""
        return sorted(
            (m for m in self.models if m.step is not None),
            key=lambda m: -1 if m.step is None else m.step,
        )

    @property
    def terms(self) -> list[Any]:
        """Terms of the winning model under the search criterion."""
        return list(self.best().terms)

    @property
    def value(self) -> float:
        """Criterion value of the winning model under the search criterion."""
        return float(getattr(self.best(), self.criterion))

    @property
    def ids(self) -> list[str]:
        return [m.id for m in self.models]

    def __len__(self) -> int:
        return len(self.models)

    def __iter__(self) -> Iterator[Candidate]:
        return iter(self.models)

    def __contains__(self, item: object) -> bool:
        return isinstance(item, str) and any(m.id == item for m in self.models)

    def __getitem__(self, model_id: str) -> Candidate:
        from svy.errors import UsageError

        if not isinstance(model_id, str):
            example = self.models[0].id if self.models else "m0"
            raise UsageError(
                title="Model ID must be a string",
                detail=f"Got {model_id!r}.",
                got=model_id,
                hint=f"Look up candidates by string ID, e.g. sw[{example!r}].",
            )
        for m in self.models:
            if m.id == model_id:
                return m
        raise UsageError(
            title="Unknown model ID",
            detail=f"{model_id!r} is not among the evaluated models.",
            got=model_id,
            expected=self.ids,
            hint="Inspect available IDs with sw.ids or sw.to_polars().",
        )

    def _resolve_criterion(self, criterion: str | None) -> Literal["aic", "bic", "kic"]:
        if criterion is None:
            return self.criterion
        v = str(criterion).strip().lower()
        if v not in _STEPWISE_CRITERIA:
            from svy.errors import UsageError

            raise UsageError(
                title="Unknown criterion",
                detail=f"criterion={criterion!r}.",
                param="criterion",
                got=criterion,
                expected=list(_STEPWISE_CRITERIA),
            )
        return v  # type: ignore[return-value]

    def _ranked(self, criterion: str | None) -> list[Candidate]:
        crit = self._resolve_criterion(criterion)
        # Ties prefer path models, then earlier evaluation order.
        indexed = sorted(
            enumerate(self.models),
            key=lambda pair: (getattr(pair[1], crit), pair[1].step is None, pair[0]),
        )
        return [m for _, m in indexed]

    def best(self, criterion: Literal["aic", "bic", "kic"] | None = None) -> Candidate:
        """Lowest-criterion candidate among the models evaluated (no refit)."""
        return self._ranked(criterion)[0]

    def top(
        self, n: int = 5, criterion: Literal["aic", "bic", "kic"] | None = None
    ) -> list[Candidate]:
        """Top `n` evaluated candidates ranked by `criterion` (no refit)."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            from svy.errors import UsageError

            raise UsageError(
                title="Invalid n",
                detail=f"n={n!r}; expected an integer >= 1.",
                param="n",
                got=n,
            )
        return self._ranked(criterion)[:n]

    def _select_candidates(
        self,
        model: str | None,
        models: Sequence[str] | None,
        top: int | None,
        criterion: Literal["aic", "bic", "kic"] | None,
    ) -> tuple[list[Candidate], bool]:
        from svy.errors import UsageError

        specified = [
            name
            for name, val in (("model", model), ("models", models), ("top", top))
            if val is not None
        ]
        if len(specified) > 1:
            raise UsageError(
                title="Choose one way to pick model(s)",
                detail=f"Got {', '.join(specified)}; pass at most one of model=, models=, or top=.",
                param=specified[0],
            )
        if criterion is not None and (model is not None or models is not None):
            raise UsageError(
                title="criterion= cannot be combined with explicit model IDs",
                detail="Drop criterion= when passing model= or models=.",
                param="criterion",
            )
        if models is not None:
            if isinstance(models, str):
                raise UsageError(
                    title="models= takes a sequence of IDs",
                    detail=f"Got a single string {models!r}.",
                    param="models",
                    got=models,
                    hint=f"Use model={models!r} for one model, or models=[{models!r}] for a list.",
                )
            if not models:
                raise UsageError(
                    title="No models specified",
                    detail="models= must contain at least one model ID.",
                    param="models",
                )
            return [self[mid] for mid in models], True
        if top is not None:
            return self.top(top, criterion=criterion), True
        if model is not None:
            return [self[model]], False
        return [self.best(criterion=criterion)], False

    def _fit(
        self,
        method_name: str,
        *,
        model: str | None,
        models: Sequence[str] | None,
        top: int | None,
        criterion: Literal["aic", "bic", "kic"] | None,
        overrides: dict[str, Any],
    ) -> SAEResults | list[SAEResults]:
        from svy.errors import UsageError

        calls = getattr(self, "_calls", None)
        if calls is None:
            raise UsageError(
                title="Nothing to fit",
                detail=(
                    f"Only Stepwise results returned by stepwise() in this session keep "
                    f"the call needed for {method_name}(); decoded or copied results do not."
                ),
                hint=f"Call {method_name}(..., x=sw.terms) directly.",
            )
        if method_name not in calls:
            if method_name == "eblup" and "ebp" in calls:
                raise UsageError(
                    title="eblup() does not take a transformation",
                    detail=(
                        "This stepwise search transformed the outcome; eblup() fits an "
                        "untransformed model."
                    ),
                    hint=(
                        "Call sw.ebp(...) for transformed outcomes, or run "
                        "stepwise(..., transformation='none') for eblup()."
                    ),
                )
            avail = ", ".join(f".{k}()" for k in calls)
            raise UsageError(
                title=f"{method_name}() is not available for this stepwise result",
                detail=f"Available fit method(s) on this Stepwise: {avail}.",
                hint=f"Call {avail} instead.",
            )
        blocked = sorted(_BLOCKED_STEPWISE_ARGS & set(overrides))
        if blocked:
            raise UsageError(
                title="Argument fixed by stepwise selection",
                detail=f"Cannot override {', '.join(map(repr, blocked))} in Stepwise.{method_name}().",
                param=blocked[0],
                got=blocked,
                hint=f"Call {method_name}(..., x=sw.terms) directly to change y, x, or area.",
            )
        call = calls[method_name]
        merged = call.arguments | overrides
        for req in _REQUIRED_FIT_ARGS.get(method_name, ()):
            if merged.get(req) is None:
                raise UsageError(
                    title=f"{req} is required",
                    detail=f"{method_name}() requires {req}=.",
                    param=req,
                    hint=f"Pass {req}=... to sw.{method_name}().",
                )
        chosen, plural = self._select_candidates(model, models, top, criterion)
        results = []
        for cand in chosen:
            res = call.rerun({"x": cand.terms, **overrides})
            res._label = cand.id
            results.append(res)
        return results if plural else results[0]

    @overload
    def fh(
        self,
        *,
        model: str | None = None,
        models: None = None,
        top: None = None,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> SAEResults: ...

    @overload
    def fh(
        self,
        *,
        model: None = None,
        models: Sequence[str],
        top: None = None,
        criterion: None = None,
        **overrides: Any,
    ) -> list[SAEResults]: ...

    @overload
    def fh(
        self,
        *,
        model: None = None,
        models: None = None,
        top: int,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> list[SAEResults]: ...

    def fh(
        self,
        *,
        model: str | None = None,
        models: Sequence[str] | None = None,
        top: int | None = None,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> SAEResults | list[SAEResults]:
        """Fit Fay-Herriot for the selected candidate(s), reusing stepwise settings.

        Parameters
        ----------
        model
            Single candidate ID (e.g. "m4") to fit; returns `SAEResults`.
        models
            Sequence of candidate IDs to fit; returns `list[SAEResults]`.
        top
            Fit the top `top` candidates by `criterion`; returns `list[SAEResults]`.
        criterion
            Criterion to rank by when choosing best or `top`; defaults to `self.criterion`.
        **overrides
            Any `AreaLevel.fh` argument except `y`, `x`, and `area`.
        """
        return self._fit(
            "fh",
            model=model,
            models=models,
            top=top,
            criterion=criterion,
            overrides=overrides,
        )

    @overload
    def eblup(
        self,
        *,
        model: str | None = None,
        models: None = None,
        top: None = None,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> SAEResults: ...

    @overload
    def eblup(
        self,
        *,
        model: None = None,
        models: Sequence[str],
        top: None = None,
        criterion: None = None,
        **overrides: Any,
    ) -> list[SAEResults]: ...

    @overload
    def eblup(
        self,
        *,
        model: None = None,
        models: None = None,
        top: int,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> list[SAEResults]: ...

    def eblup(
        self,
        *,
        model: str | None = None,
        models: Sequence[str] | None = None,
        top: int | None = None,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> SAEResults | list[SAEResults]:
        """Fit BHF EBLUP for the selected candidate(s), reusing unit stepwise settings.

        Parameters
        ----------
        model
            Single candidate ID (e.g. "m4") to fit; returns `SAEResults`.
        models
            Sequence of candidate IDs to fit; returns `list[SAEResults]`.
        top
            Fit the top `top` candidates by `criterion`; returns `list[SAEResults]`.
        criterion
            Criterion to rank by when choosing best or `top`; defaults to `self.criterion`.
        **overrides
            Any `UnitLevel.eblup` argument except `y`, `x`, and `area`.
        """
        return self._fit(
            "eblup",
            model=model,
            models=models,
            top=top,
            criterion=criterion,
            overrides=overrides,
        )

    @overload
    def ebp(
        self,
        *,
        model: str | None = None,
        models: None = None,
        top: None = None,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> SAEResults: ...

    @overload
    def ebp(
        self,
        *,
        model: None = None,
        models: Sequence[str],
        top: None = None,
        criterion: None = None,
        **overrides: Any,
    ) -> list[SAEResults]: ...

    @overload
    def ebp(
        self,
        *,
        model: None = None,
        models: None = None,
        top: int,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> list[SAEResults]: ...

    def ebp(
        self,
        *,
        model: str | None = None,
        models: Sequence[str] | None = None,
        top: int | None = None,
        criterion: Literal["aic", "bic", "kic"] | None = None,
        **overrides: Any,
    ) -> SAEResults | list[SAEResults]:
        """Fit Molina-Rao EBP for the selected candidate(s), reusing unit stepwise settings.

        Parameters
        ----------
        model
            Single candidate ID (e.g. "m4") to fit; returns `SAEResults`.
        models
            Sequence of candidate IDs to fit; returns `list[SAEResults]`.
        top
            Fit the top `top` candidates by `criterion`; returns `list[SAEResults]`.
        criterion
            Criterion to rank by when choosing best or `top`; defaults to `self.criterion`.
        **overrides
            Any `UnitLevel.ebp` argument except `y`, `x`, and `area`.
        """
        return self._fit(
            "ebp",
            model=model,
            models=models,
            top=top,
            criterion=criterion,
            overrides=overrides,
        )

    def to_polars(self) -> pl.DataFrame:
        """All distinct evaluated candidates as a Polars DataFrame."""
        has_sigma_e2 = any(m.sigma_e2 is not None for m in self.models)
        has_rho = any(m.rho is not None for m in self.models)
        rows = []
        for m in self.models:
            row: dict[str, Any] = {
                "id": m.id,
                "step": m.step,
                "change": m.change,
                "terms": [_term_label(t) for t in m.terms],
                "n_params": m.n_params,
                "log_likelihood": m.log_likelihood,
                "aic": m.aic,
                "bic": m.bic,
                "kic": m.kic,
                "sigma_u2": m.sigma_u2,
            }
            if has_sigma_e2:
                row["sigma_e2"] = m.sigma_e2
            if has_rho:
                row["rho"] = m.rho
            row["max_vif"] = m.max_vif
            rows.append(row)
        schema: dict[str, Any] = {
            "id": pl.Utf8,
            "step": pl.Int64,
            "change": pl.Utf8,
            "terms": pl.List(pl.Utf8),
            "n_params": pl.Int64,
            "log_likelihood": pl.Float64,
            "aic": pl.Float64,
            "bic": pl.Float64,
            "kic": pl.Float64,
            "sigma_u2": pl.Float64,
        }
        if has_sigma_e2:
            schema["sigma_e2"] = pl.Float64
        if has_rho:
            schema["rho"] = pl.Float64
        schema["max_vif"] = pl.Float64
        return pl.DataFrame(rows, schema=schema)

    def __str__(self) -> str:
        try:
            from svy.ui.printing import render_rich_to_str, resolve_width

            return render_rich_to_str(self, width=resolve_width(self))
        except Exception:
            best = self.best()
            names = [_term_label(t) for t in best.terms]
            return (
                f"Selected {best.id} {names} by {self.criterion.upper()} = {self.value:.4f} "
                f"in {len(self.path) - 1} steps ({len(self.models)} evaluated, {self.n_areas} areas)"
            )

    def __rich_console__(self, console: Any, options: Any) -> Any:
        from rich.markup import escape

        from svy.ui.printing import make_panel

        best = self.best()
        path = self.path
        has_sigma_e2 = any(m.sigma_e2 is not None for m in self.models)
        has_rho = any(m.rho is not None for m in self.models)

        grid = Table.grid(padding=(0, 2))
        for _ in range(2):
            grid.add_column(style="bold")
            grid.add_column(justify="right")
        grid.add_row("Outcome", self.y, "Criterion", self.criterion.upper())
        grid.add_row("Direction", self.direction, "Steps", str(len(path) - 1))
        grid.add_row("No. Areas", str(self.n_areas), "Models Evaluated", str(len(self.models)))
        if self.n_obs is not None and self.n_obs != self.n_areas:
            grid.add_row("No. Obs", str(self.n_obs), "", "")

        tbl = Table(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )
        tbl.add_column("Step", justify="right", no_wrap=True)
        tbl.add_column("Change", justify="left", no_wrap=True)
        tbl.add_column("ID", justify="left", no_wrap=True)
        tbl.add_column("k", justify="right", no_wrap=True)
        tbl.add_column("AIC", justify="right", no_wrap=True)
        tbl.add_column("BIC", justify="right", no_wrap=True)
        tbl.add_column("KIC", justify="right", no_wrap=True)
        tbl.add_column("sigma_u2", justify="right", no_wrap=True)
        if has_sigma_e2:
            tbl.add_column("sigma_e2", justify="right", no_wrap=True)
        if has_rho:
            tbl.add_column("rho", justify="right", no_wrap=True)

        for m in path:
            style = "bold" if m.id == best.id else ""
            cells = [
                str(m.step),
                m.change or "",
                m.id,
                str(m.n_params),
                f"{m.aic:.2f}",
                f"{m.bic:.2f}",
                f"{m.kic:.2f}",
                f"{m.sigma_u2:.4g}",
            ]
            if has_sigma_e2:
                cells.append(_cell(m.sigma_e2, ".4g"))
            if has_rho:
                cells.append(_cell(m.rho, ".4f"))
            tbl.add_row(*cells, style=style)

        calls = getattr(self, "_calls", None)
        fit_hint = " or ".join(f".{k}()" for k in calls) if calls else ".fh()"
        best_rhs = " + ".join(_term_label(t) for t in best.terms) or "(intercept)"
        footer = Text(
            f"Best: {best.id} ({best_rhs}), {self.criterion.upper()} = {self.value:.4f}. "
            f"Call {fit_hint} to fit or .to_polars() for all {len(self.models)} evaluated models."
        )
        content = Group(grid, Text(""), tbl, Text(""), footer)
        title = (
            f"Stepwise: [bold]{escape(self.criterion.upper())}[/bold] ({escape(self.direction)})"
        )
        yield make_panel([content], title=title, obj=self, kind="estimate")


class BenchmarkReport(msgspec.Struct, frozen=True):
    """Each group's size-weighted mean before benchmarking, against its target."""

    method: str
    groups: list[Any]
    targets: list[Number]
    before: list[Number]

    def __str__(self) -> str:
        rel = [abs(t / b - 1) if b else float("inf") for t, b in zip(self.targets, self.before)]
        i = int(np.argmax(rel))
        return (
            f"Benchmarked ({self.method}) to {len(self.groups)} group target"
            f"{'s' if len(self.groups) != 1 else ''}; largest change {rel[i]:.1%} "
            f"(group {self.groups[i]!r})"
        )


class DiagTest(msgspec.Struct, frozen=True):
    """One model-level check; `statistic` alone when there is no test."""

    name: str
    applies_to: str  # residuals | area_effects | model
    statistic: Number | None
    df: Number | None = None
    p_value: Number | None = None
    indicator: str | None = None
    time: Any = None


class Finding(msgspec.Struct, frozen=True):
    """A rule a fit failed, with svy's warning fields."""

    code: str
    level: str
    title: str
    detail: str
    hint: str | None = None
    indicator: str | None = None
    time: Any = None


class FitSettings(msgspec.Struct, frozen=True):
    method: str
    mse: str
    n_reps: int | None = None
    seed: int | None = None
    transformation: str | None = None
    backtransform: str | None = None
    eff_size: str | None = None
    benchmark: str | None = None


class Diagnostics(msgspec.Struct):
    """Everything the checks and plots of one fit read; nothing refers back to the data."""

    table: dict[str, list[Any]]  # one row per predicted area
    tests: list[DiagTest]
    settings: FitSettings
    n_params: int
    benchmark: BenchmarkReport | None = None
    units: dict[str, list[Any]] | None = None  # unit level: one row per sampled unit
    level: Literal["area", "unit"] = "area"

    def findings(
        self,
        *,
        alpha: float = 0.05,
        cv_max: float = 0.3,
        boundary_tol: float = BOUNDARY_TOL,
        cooks_max: float | None = None,  # None: 4 / number of sampled areas
        shift_max: float = 0.1,
        vif_max: float = 10.0,
    ) -> list[Finding]:
        """Rules applied to the stored statistics; thresholds are the caller's."""
        if self.level == "unit":
            from svy_sae.unit._diagnostics import apply_unit_rules

            return apply_unit_rules(
                self,
                alpha=alpha,
                cooks_max=cooks_max,
                boundary_tol=boundary_tol,
                vif_max=vif_max,
            )
        from svy_sae.area._diagnostics import apply_rules

        return apply_rules(
            self,
            alpha=alpha,
            cv_max=cv_max,
            boundary_tol=boundary_tol,
            cooks_max=cooks_max,
            shift_max=shift_max,
            vif_max=vif_max,
        )

    def calibration(
        self,
        *,
        targets: float | Mapping[Any, float] | pl.DataFrame,
        data: pl.DataFrame,
        area: str,
        pop_size: str,
        by: str | None = None,
        value: str | None = None,
    ) -> pl.DataFrame:
        """Size-weighted mean of the estimates in each group against its target; adjusts nothing.

        Arguments as for `Benchmark`. `difference` is aggregate / target - 1.
        """
        if self.level != "area":
            from svy.errors import UsageError

            raise UsageError(
                title="Calibration check is only available for area-level fits",
                detail="Unit-level diagnostics do not store area-level predictions.",
                hint="Aggregate unit-level predictions from to_polars('predictions') directly.",
            )
        from svy_sae.area._diagnostics import calibration

        return calibration(
            self,
            targets=targets,
            data=data,
            area=area,
            pop_size=pop_size,
            by=by,
            value=value,
        )

    def test(self, name: str) -> DiagTest | None:
        return next((t for t in self.tests if t.name == name), None)


def enc_hook(obj: Any) -> Any:
    if isinstance(obj, (np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pl.DataType):
        return str(obj)
    raise TypeError(f"Encoding objects of type {type(obj)} is unsupported")


def _dtype(text: str) -> pl.DataType:
    """The polars type that prints as `text`."""
    node = ast.parse(text, mode="eval").body
    kwargs = {}
    if isinstance(node, ast.Call):
        kwargs = {str(k.arg): ast.literal_eval(k.value) for k in node.keywords}
        node = node.func
    cls = getattr(pl, getattr(node, "id", ""), None)
    if not (isinstance(cls, type) and issubclass(cls, pl.DataType)):
        raise ValueError(f"unknown area id type {text!r}")
    return cls(**kwargs)


# dict=True: the call kept for refit() is an attribute outside the fields, so it is never encoded.
class SAEResults(msgspec.Struct, dict=True):
    """A fitted model: estimates, predictions and diagnostics."""

    level: Literal["Area Level", "Unit Level"]
    y: str
    model_type: str
    stats: SAEStats
    fixed_effects: list[FixedEffect]
    variance_components: list[VarianceComponent]
    prediction: list[SAEPred]
    area_match: AreaMatch | None = None
    benchmark: BenchmarkReport | None = None
    diagnostics: Diagnostics | None = None
    neighbors: dict[str, list[Any]] | None = None  # spatial fits: the W pairs used

    _print_width: int | None = None
    PRINT_WIDTH: int | None = None
    _area_dtype: Any = None  # restored on the area column by to_polars

    def __post_init__(self) -> None:
        if isinstance(self._area_dtype, str):  # decoded: the text enc_hook wrote
            self._area_dtype = _dtype(self._area_dtype)

    def component(
        self, name: str, *, indicator: str | None = None, time: Any = None
    ) -> VarianceComponent | None:
        """The variance component with this name (and indicator and time, when keyed).

        Parameters
        ----------
        name
            E.g. "area", "residual" or "rho_spatial".
        indicator, time
            The indicator and period of the component, for fits keyed by them.
        """
        return next(
            (
                c
                for c in self.variance_components
                if c.name == name and c.indicator == indicator and c.time == time
            ),
            None,
        )

    def findings(
        self,
        *,
        alpha: float = 0.05,
        cv_max: float = 0.3,
        boundary_tol: float = BOUNDARY_TOL,
        cooks_max: float | None = None,
        shift_max: float = 0.1,
        vif_max: float = 10.0,
    ) -> pl.DataFrame:
        """Rules the fit fails at these thresholds, one row each.

        Parameters
        ----------
        alpha
            Significance level of the tests: normality, bias against the direct
            estimates, residual patterns.
        cv_max
            CV above which an area is flagged; area level only.
        boundary_tol
            The area variance is at the boundary when below this: as a ratio to the
            median sampling variance at area level, as the intraclass correlation
            at unit level.
        cooks_max
            Cook's distance above which an area is influential. None takes
            4 / number of sampled areas.
        shift_max
            Relative change by benchmarking above which a group is flagged.
        vif_max
            Variance inflation factor above which a covariate is flagged.
        """
        found = self._require_diagnostics().findings(
            alpha=alpha,
            cv_max=cv_max,
            boundary_tol=boundary_tol,
            cooks_max=cooks_max,
            shift_max=shift_max,
            vif_max=vif_max,
        )
        schema = {f: pl.Utf8 for f in ("code", "level", "title", "detail", "hint")}
        return _frame(msgspec.to_builtins(found, enc_hook=enc_hook), schema)

    def refit(self, **changes: Any) -> SAEResults:
        """The same fit with some of its arguments changed, e.g. refit(mse="bootstrap").

        Parameters
        ----------
        **changes
            Arguments of the `fh`, `eblup` or `ebp` call that made these results.
        """
        call = getattr(self, "_call", None)
        if call is None:
            from svy.errors import UsageError

            raise UsageError(
                title="Nothing to refit",
                detail=(
                    "Only results returned by fh(), eblup() or ebp() in this session keep "
                    "the call that made them; decoded or copied results do not."
                ),
                hint="Call the estimator again with the arguments you want.",
            )
        return call.rerun(changes)

    @property
    def plots(self):
        """Plots of the stored diagnostics."""
        from svy_sae.plots import ResultsPlots

        return ResultsPlots(self)

    def to_dict(self) -> dict[str, Any]:
        # msgspec.to_builtins has no `exclude` parameter; drop the display-only
        # fields from the result instead.
        data = msgspec.to_builtins(self, enc_hook=enc_hook)
        data.pop("_print_width", None)
        data.pop("PRINT_WIDTH", None)
        data.pop("_area_dtype", None)
        return data

    def to_polars(
        self,
        component: Literal[
            "fixed",
            "variance_components",
            "predictions",
            "diagnostics",
            "units",
            "tests",
            "findings",
            "benchmark",
            "neighbors",
        ] = "fixed",
    ) -> pl.DataFrame:
        """One part of the results as a table.

        Parameters
        ----------
        component
            "fixed", the coefficients; "predictions", one row per area (and
            indicator, period); "variance_components", the variances and correlations;
            "diagnostics", one row per area with residuals, shrinkage and
            influence; "units", at unit level, one row per sampled unit with
            residuals and influence; "tests", model-level checks; "findings", rules
            failed at the default thresholds; "benchmark", each group's target and
            the change made; "neighbors", for spatial fits, the pairs behind W.
        """
        if component in ("diagnostics", "units", "tests", "findings"):
            return self._diagnostics_frame(component)
        if component == "benchmark":
            if self.benchmark is None:
                raise ValueError("These results were not benchmarked.")
            b = self.benchmark
            return pl.DataFrame(
                {"group": b.groups, "target": b.targets, "before": b.before}
            ).with_columns(change=pl.col("target") / pl.col("before") - 1)
        if component == "neighbors":
            if self.neighbors is None:
                raise ValueError("Only spatial fits have neighbours.")
            df = pl.DataFrame(self.neighbors)
            if self._area_dtype is not None:
                df = df.with_columns(pl.col("area", "neighbor").cast(self._area_dtype))
            return df
        if component == "fixed":
            nullable = ("se", "t_score", "p_value", "lci", "uci")
            df = pl.DataFrame(
                msgspec.to_builtins(self.fixed_effects, enc_hook=enc_hook),
                schema_overrides=dict.fromkeys(nullable, pl.Float64),
            )
            return _keyed(df)
        elif component == "predictions":
            df = pl.DataFrame(
                msgspec.to_builtins(self.prediction, enc_hook=enc_hook),
                schema_overrides=dict.fromkeys(("mse", "cv", "lci", "uci"), pl.Float64),
            )
            if self._area_dtype is not None:
                df = df.with_columns(pl.col("area").cast(self._area_dtype))
            return _keyed(df, ("time",))
        elif component == "variance_components":
            return _keyed(
                pl.DataFrame(msgspec.to_builtins(self.variance_components, enc_hook=enc_hook))
            )
        else:
            valid = [
                "fixed",
                "predictions",
                "variance_components",
                "diagnostics",
                "tests",
                "findings",
                "benchmark",
                "units",
                "neighbors",
            ]
            close = difflib.get_close_matches(str(component), valid, n=1)
            hint = f" Did you mean '{close[0]}'?" if close else ""
            raise ValueError(f"Invalid component '{component}'.{hint} Expected one of {valid}.")

    def _require_diagnostics(self) -> Diagnostics:
        if self.diagnostics is None:
            raise ValueError(f"No diagnostics for this fit ({self.level}).")
        return self.diagnostics

    def _diagnostics_frame(self, component: str) -> pl.DataFrame:
        d = self._require_diagnostics()
        if component == "tests":
            schema = {"name": pl.Utf8, "applies_to": pl.Utf8, "statistic": pl.Float64}
            schema |= {"df": pl.Float64, "p_value": pl.Float64}
            return _frame(msgspec.to_builtins(d.tests, enc_hook=enc_hook), schema)
        if component == "findings":
            return self.findings()
        if component == "units":
            if d.units is None:
                raise ValueError("Unit tables exist for unit-level fits only.")
            df = pl.DataFrame(d.units)
        else:
            df = pl.DataFrame(d.table)
        if self._area_dtype is not None:
            df = df.with_columns(pl.col("area").cast(self._area_dtype))
        return df

    def set_print_width(self, width: int | None) -> "SAEResults":
        """Set the width of this result's printed summary.

        Parameters
        ----------
        width
            Characters, more than 20. None uses the class default.
        """
        if width is None:
            self._print_width = None
            return self
        try:
            w = int(width)
        except Exception as ex:
            raise TypeError(f"print width must be int or None; got {width!r}") from ex
        if w <= 20:
            raise ValueError("print width must be > 20 characters.")
        self._print_width = w
        return self

    @classmethod
    def set_default_print_width(cls, width: int | None) -> None:
        """Set the printed width of every result without its own.

        Parameters
        ----------
        width
            Characters, more than 20. None uses the SVY_PRINT_WIDTH environment
            variable, else svy's default.
        """
        if width is None:
            cls.PRINT_WIDTH = None
            return
        try:
            w = int(width)
        except Exception as ex:
            raise TypeError(f"class print width must be int or None; got {width!r}") from ex
        if w <= 20:
            raise ValueError("class print width must be > 20 characters.")
        cls.PRINT_WIDTH = w

    def __str__(self) -> str:
        try:
            from svy.ui.printing import render_rich_to_str, resolve_width

            w = resolve_width(self)
            return render_rich_to_str(self, width=w)
        except Exception:
            return repr(self)

    def __rich_console__(self, console, options):
        st = self.stats
        stats_rows = [
            ("Method", st.method, "Log Likelihood", f"{st.log_likelihood:.4f}"),
            ("No. Areas", str(st.n_areas), "AIC", f"{st.aic:.4f}"),
            ("No. Obs", str(st.n_obs), "BIC", f"{st.bic:.4f}"),
            ("", "", "KIC", f"{st.kic:.4f}"),
        ]

        stats_grid = Table.grid(padding=(0, 2))
        stats_grid.add_column(style="bold")
        stats_grid.add_column(justify="right")
        stats_grid.add_column(style="bold")
        stats_grid.add_column(justify="right")

        for r in stats_rows:
            stats_grid.add_row(*r)

        fe_table = Table(
            show_header=True,
            header_style="bold",
            box=box.SIMPLE_HEAVY,
            show_edge=True,
            show_lines=False,
            pad_edge=False,
            expand=False,
        )
        fe_table.add_column("Term", justify="left")
        fe_table.add_column("Estimate", justify="right")
        fe_table.add_column("Std.Err", justify="right")
        fe_table.add_column("z", justify="right")
        fe_table.add_column("p-value", justify="right")
        fe_table.add_column("[0.025", justify="right")
        fe_table.add_column("0.975]", justify="right")

        for fe in self.fixed_effects:
            p_style = "bold red" if fe.p_value is not None and fe.p_value < 0.05 else ""
            fe_table.add_row(
                Text(str(fe.term)),
                _cell(fe.est, ".4f"),
                _cell(fe.se, ".4f"),
                _cell(fe.t_score, ".2f"),
                Text(_cell(fe.p_value, ".4f"), style=p_style),
                _cell(fe.lci, ".4f"),
                _cell(fe.uci, ".4f"),
            )

        lines = []
        for c in self.variance_components:
            keys = ", ".join(str(k) for k in (c.indicator, c.time) if k is not None)
            label = f"{c.name} [{keys}]" if keys else c.name
            se = f" (se {c.se:.4g})" if c.se is not None else ""
            lines.append(f"{label} {c.kind}: {c.est:.6g}{se}")
        re_text = Text.assemble(("Variance components: ", "bold"), "; ".join(lines))

        parts = [stats_grid, Text(""), fe_table, Text(""), re_text]
        if self.area_match is not None:
            parts += [Text(""), Text(str(self.area_match))]
        if self.benchmark is not None:
            parts += [Text(""), Text(str(self.benchmark))]
        if self.diagnostics is not None:
            found = self.diagnostics.findings()
            lines = [f"- {f.title}" for f in found[:5]]
            if len(found) > 5:
                lines.append(f"- and {len(found) - 5} more (to_polars('findings'))")
            text = (
                "Findings:\n" + "\n".join(lines)
                if found
                else "No findings under the default rules."
            )
            parts += [Text(""), Text(text)]
        from rich.markup import escape

        content = Group(*parts)
        title = f"SAE: [bold]{escape(self.model_type)}[/bold] - {escape(self.level)}"
        from svy.ui.printing import make_panel

        yield make_panel([content], title=title, obj=self, kind="estimate")


def _cell(value: float | None, spec: str) -> str:
    return "—" if value is None or np.isnan(value) else format(value, spec)


def _keyed(df: pl.DataFrame, keys: tuple[str, ...] = ("indicator", "time")) -> pl.DataFrame:
    """Drop key columns no row uses."""
    unused = [k for k in keys if k in df.columns and df[k].null_count() == df.height]
    return df.drop(unused)


def _frame(rows: list[dict], schema: dict) -> pl.DataFrame:
    """Rows to a frame with `schema`'s columns typed; key columns are inferred, then pruned."""
    if not rows:
        return pl.DataFrame(schema=schema)
    return _keyed(pl.DataFrame(rows).cast(schema))


_CRITERIA = ("log_likelihood", "aic", "bic", "kic")
_R2 = ("fh_r2", "adj_r2", "r2_marginal", "r2_conditional")


def compare(
    *fits: SAEResults,
    labels: list[str] | None = None,
    by: Literal["fit", "area"] = "fit",
    cv_max: float = 0.3,
) -> pl.DataFrame:
    """Fits side by side: one row per fit (and indicator), or by="area" their estimates.

    Information criteria are given only when the likelihoods are comparable: the same
    data on the same scale, the same method and, under REML, the same fixed effects.
    CVs are in absolute value and leave out areas predicted at 0; mean_cv, max_cv and
    n_cv_above are null for a fit without an MSE, as ebp(n_reps=0).

    Parameters
    ----------
    *fits
        Results of `fh`, `eblup` or `ebp`.
    labels
        One unique label per fit. None labels each by its model, numbering repeats.
    by
        "fit" gives one row per fit; "area" gives each fit's prediction, MSE and CV
        side by side for every area any fit predicts.
    cv_max
        CV threshold of n_cv_above and of the findings counted.
    """
    from svy.errors import UsageError

    if not fits:
        raise UsageError(title="Nothing to compare", detail="compare() needs at least one fit.")
    for f in fits:
        if not isinstance(f, SAEResults):
            raise TypeError(f"compare() takes SAEResults, got {type(f).__name__}.")
    if by not in ("fit", "area"):
        raise UsageError(
            title="Unknown by",
            detail=f"by={by!r} is not available.",
            param="by",
            got=by,
            expected=["fit", "area"],
        )
    labels = _labels(fits, labels)
    multi = any(len({p.indicator for p in f.prediction}) > 1 for f in fits)
    if by == "area":
        return _compare_areas(fits, labels, multi)
    return _compare_fits(fits, labels, multi, cv_max)


def _labels(fits, labels) -> list[str]:
    from svy.errors import UsageError

    if labels is None:
        seen: dict[str, int] = {}
        out = []
        for f in fits:
            base = getattr(f, "_label", None) or f.model_type
            seen[base] = seen.get(base, 0) + 1
            n = seen[base]
            out.append(base if n == 1 else f"{base} ({n})")
        return out
    labels = list(labels)
    if len(labels) != len(fits):
        raise UsageError(
            title="One label per fit",
            detail=f"{len(fits)} fits but {len(labels)} labels.",
            param="labels",
        )
    repeated = sorted({lb for lb in labels if labels.count(lb) > 1})
    if repeated:
        raise UsageError(
            title="Labels must be unique",
            detail=f"Repeated labels: {repeated}.",
            param="labels",
            got=labels,
        )
    return labels


def _not_comparable(fits) -> tuple[str, str] | None:
    """Why the likelihoods of these fits cannot be compared, with what to do about it."""
    if len(fits) < 2:
        return None
    keys = [f.stats.data_key for f in fits]
    if None in keys:
        return (
            "Some fits do not record the data they were fitted on",
            "Refit them with this version of svy-sae.",
        )
    if len(set(keys)) > 1:
        return (
            "The fits use different data, sampling variances or scales",
            "Compare criteria only between fits of the same data on the same scale.",
        )
    if len({f.stats.method.upper() for f in fits}) > 1:
        return ("The fits mix REML and ML", "Fit all of them with the same method.")
    terms = {frozenset((fe.term, fe.indicator, fe.time) for fe in f.fixed_effects) for f in fits}
    if fits[0].stats.method.upper() == "REML" and len(terms) > 1:
        return (
            "REML likelihoods of models with different fixed effects are not comparable",
            "Refit with method='ml' to compare covariates.",
        )
    return None


def _compare_fits(fits, labels, multi, cv_max) -> pl.DataFrame:
    import warnings

    reason = _not_comparable(fits)
    if reason is not None:
        from svy.errors import ModelWarning

        warnings.warn(
            ModelWarning(
                title="Information criteria not comparable",
                detail=f"{reason[0]}; log_likelihood, aic, bic and kic are null.",
                hint=reason[1],
            ),
            stacklevel=3,
        )
    rows = []
    for f, label in zip(fits, labels):
        tests = {} if f.diagnostics is None else {t.name: t.statistic for t in f.diagnostics.tests}
        n_findings = None if f.diagnostics is None else len(f.diagnostics.findings(cv_max=cv_max))
        indicators = dict.fromkeys(p.indicator for p in f.prediction)
        for indicator in indicators:
            preds = [p for p in f.prediction if p.indicator == indicator]
            cvs = np.abs([p.cv for p in preds if p.cv is not None])
            cvs = cvs[np.isfinite(cvs)]
            row: dict[str, Any] = {
                "label": label,
                "model": f.model_type,
                "level": f.level,
                "method": f.stats.method.upper(),
                "n_obs": f.stats.n_obs,
                "n_areas": f.stats.n_areas,
                "n_predicted": len({p.area for p in preds}),
            }
            if multi:
                row["indicator"] = indicator
            for c in _CRITERIA:
                row[c] = None if reason else float(getattr(f.stats, c))
            for vc in f.variance_components:
                prefix = {"variance": "var_", "covariance": "cov_"}.get(vc.kind, "")
                row[prefix + vc.name] = float(vc.est)
            for name in _R2:
                if tests.get(name) is not None:
                    row[name] = tests[name]
            row["mean_cv"] = float(cvs.mean()) if cvs.size else None
            row["max_cv"] = float(cvs.max()) if cvs.size else None
            row["n_cv_above"] = int((cvs > cv_max).sum()) if cvs.size else None
            row["n_findings"] = n_findings
            rows.append(row)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    tail = ["mean_cv", "max_cv", "n_cv_above", "n_findings"]
    columns = [c for c in columns if c not in tail] + tail
    text = {"label", "model", "level", "method", "indicator"}
    counts = {"n_obs", "n_areas", "n_predicted", "n_cv_above", "n_findings"}
    schema = {
        c: pl.Utf8 if c in text else pl.Int64 if c in counts else pl.Float64 for c in columns
    }
    return pl.DataFrame({c: [r.get(c) for r in rows] for c in columns}, schema=schema)


def _compare_areas(fits, labels, multi) -> pl.DataFrame:
    from svy.errors import UsageError

    frames = []
    for f, label in zip(fits, labels):
        df = f.to_polars("predictions")
        time = ["time"] if "time" in df.columns else []
        keys = ["area", *time, *(["indicator"] if multi else [])]
        frames.append(
            df.select(
                *keys,
                pl.col("pred").alias(f"pred_{label}"),
                pl.col("mse").alias(f"mse_{label}"),
                pl.col("cv").alias(f"cv_{label}"),
            )
        )
    key_sets = {
        tuple(c for c in df.columns if c in ("area", "time", "indicator")) for df in frames
    }
    if len(key_sets) > 1:
        raise UsageError(
            title="Fits keyed differently",
            detail="Some fits have periods (time) and others do not.",
            hint="Compare panel fits with panel fits.",
        )
    keys = list(key_sets.pop())
    dtypes = {tuple(df.schema[k] for k in keys) for df in frames}
    if len(dtypes) > 1:
        raise UsageError(
            title="Area ids of different types",
            detail=f"The fits' {', '.join(keys)} columns have types {sorted(map(str, dtypes))}.",
            hint="Use the same area id column, with the same type, in every fit.",
        )
    out = frames[0]
    for df in frames[1:]:
        out = out.join(df, on=keys, how="full", coalesce=True, nulls_equal=True)
    return out.sort(keys, nulls_last=True)
