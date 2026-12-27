"""Specs passed to the estimators: transforms, benchmarks, area-effect structures, indicators.

- Each spec carries only its own options, so invalid combinations cannot be written.
- Suffixed transform names leave `Log`/`Logit` free for link functions.
"""

from __future__ import annotations

import math

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import EnumType, StrEnum, nonmember, unique
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

from svy.utils import experimental
from svy_sae._common import options


if TYPE_CHECKING:
    import numpy as np
    import polars as pl

    from svy_sae.proximity import Prox


def _backtransform(kind: str, value: str, allowed: tuple[str, ...]) -> str:
    v = str(value).strip().lower()
    if v not in allowed:
        raise ValueError(
            f"backtransform={value!r} is not available for the {kind} transformation; "
            f"expected one of {list(allowed)}."
        )
    return v


@dataclass(frozen=True)
class LogTransform:
    """Log of positive direct estimates; sampling variance by the delta method.

    Parameters
    ----------
    backtransform
        "bc", the Slud-Maiti correction, is the mean of the exponentiated area value
        given the data; "crude" adds half the analytical log-scale MSE before
        exponentiating; "naive" exponentiates the estimate.
    """

    backtransform: Literal["bc", "crude", "naive"] = "bc"
    kind: ClassVar[str] = "log"

    def __post_init__(self):
        object.__setattr__(
            self,
            "backtransform",
            _backtransform(self.kind, self.backtransform, ("bc", "crude", "naive")),
        )


@dataclass(frozen=True)
class ArcsinTransform:
    """arcsin(sqrt(p)) of proportions in [0, 1].

    Parameters
    ----------
    backtransform
        "bc" is the mean of the back-transformed area value given the data;
        "naive" inverts the transformation at the estimate.
    eff_size
        Column of effective sample sizes, giving the variance 1/(4n). None uses the
        delta method, which cannot take p = 0 or 1.
    """

    backtransform: Literal["bc", "naive"] = "bc"
    eff_size: str | None = None
    kind: ClassVar[str] = "arcsin"

    def __post_init__(self):
        object.__setattr__(
            self, "backtransform", _backtransform(self.kind, self.backtransform, ("bc", "naive"))
        )


@dataclass(frozen=True)
class LogitTransform:
    """log(p / (1 - p)) of proportions in (0, 1); sampling variance by the delta method.

    Parameters
    ----------
    backtransform
        "bc" is the mean of the back-transformed area value given the data;
        "naive" inverts the transformation at the estimate.
    """

    backtransform: Literal["bc", "naive"] = "bc"
    kind: ClassVar[str] = "logit"

    def __post_init__(self):
        object.__setattr__(
            self, "backtransform", _backtransform(self.kind, self.backtransform, ("bc", "naive"))
        )


FHTransform = LogTransform | ArcsinTransform | LogitTransform

_BY_NAME: dict[str, type] = {
    "log": LogTransform,
    "arcsin": ArcsinTransform,
    "arcsine": ArcsinTransform,
    "asin": ArcsinTransform,
    "logit": LogitTransform,
}


def resolve_fh_transform(value: str | FHTransform | None) -> FHTransform | None:
    """None for no transformation; a name gives that transformation with its defaults."""
    if value is None:
        return None
    if isinstance(value, (LogTransform, ArcsinTransform, LogitTransform)):
        return value
    if isinstance(value, str):
        key = value.strip().lower()
        if key in ("none", "identity", "no"):
            return None
        if key in _BY_NAME:
            return _BY_NAME[key]()
        raise ValueError(
            f"transformation={value!r} is not recognised. Expected one of "
            "['none', 'log', 'arcsin', 'logit'] (case-insensitive) or a "
            "LogTransform, ArcsinTransform or LogitTransform."
        )
    raise TypeError(
        "transformation must be a name or a LogTransform, ArcsinTransform or "
        f"LogitTransform; got {type(value).__name__}."
    )


_METHODS = ("ratio", "difference")


@dataclass(frozen=True, kw_only=True)
class Benchmark:
    """Adjust estimates so each group's size-weighted mean equals its target.

    Reads `pop_size`, `by` and `est_size` from `pop_data` and `data` unless `data`
    is given here.

    Parameters
    ----------
    targets
        A number benchmarks all areas together; a dict or frame gives one target
        per group.
    pop_size
        Column of area population sizes (or shares; normalised within each group).
    by
        Column of groups; required when `targets` is a dict or frame.
    method
        "ratio" scales each group's estimates by target / weighted mean;
        "difference" shifts them by target - weighted mean.
    est_size
        Column of each sampled area's survey-estimated size (sum of sample weights),
        when the targets are direct estimates from this survey; the bootstrap then
        re-estimates them in each replicate.
    value
        Column of target values when `targets` is a frame; inferred if it has two
        columns.
    data
        External frame holding `pop_size` (and `by`, `est_size`), one row per area.
    area
        Column of area keys in `data`; defaults to the model's `area`.
    """

    targets: float | Mapping[Any, float] | pl.DataFrame
    pop_size: str
    by: str | None = None
    method: Literal["ratio", "difference"] = "ratio"
    est_size: str | None = None
    value: str | None = None
    data: pl.DataFrame | None = None
    area: str | None = None

    def __post_init__(self):
        # Imported here so the transforms above stay free of svy's slow import.
        import polars as pl

        from svy.errors import UsageError

        method = str(self.method).strip().lower()
        if method not in _METHODS:
            raise ValueError(
                f"method={self.method!r} is not recognised. Expected one of {list(_METHODS)}."
            )
        object.__setattr__(self, "method", method)

        is_scalar = isinstance(self.targets, Real) and not isinstance(self.targets, bool)
        is_mapping = isinstance(self.targets, Mapping)
        is_frame = isinstance(self.targets, pl.DataFrame)
        if not (is_scalar or is_mapping or is_frame):
            raise UsageError(
                title="Invalid targets",
                detail=(
                    "targets must be a number, dict or DataFrame; "
                    f"got {type(self.targets).__name__}."
                ),
                param="targets",
                got=self.targets,
            )

        grouped = not is_scalar
        if grouped != (self.by is not None):
            raise UsageError(
                title="Targets and groups do not match",
                detail=(
                    "Grouped targets (a dict or frame) need by= to name the group column; "
                    "a single number benchmarks all areas together and takes no by=."
                ),
                param="by",
                got=self.by,
                hint="Pass by='region' with grouped targets, or a number without by=.",
            )
        if self.value is not None and not is_frame:
            raise UsageError(
                title="value= is only used with a targets frame",
                detail=f"targets is {type(self.targets).__name__}, not a DataFrame.",
                param="value",
                got=self.value,
            )

        if is_scalar:
            if not math.isfinite(float(self.targets)):
                raise UsageError(
                    title="Invalid target",
                    detail=f"Target must be a finite number; got {self.targets!r}.",
                    param="targets",
                    got=self.targets,
                )
        elif is_mapping:
            if not self.targets:
                raise UsageError(
                    title="Empty targets",
                    detail="targets mapping must have at least one group.",
                    param="targets",
                )
            for k, v in self.targets.items():
                valid = isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(float(v))
                if not valid:
                    raise UsageError(
                        title="Invalid target",
                        detail=f"Target for group {k!r} must be a finite number; got {v!r}.",
                        param="targets",
                        got=v,
                    )
        else:
            assert self.by is not None
            _require_columns(self.targets, [self.by], "targets")
            if self.value is None:
                other = [c for c in self.targets.columns if c != self.by]
                if len(other) != 1:
                    raise UsageError(
                        title="Ambiguous target column",
                        detail=(
                            f"targets has columns {self.targets.columns}; "
                            "pass value= to name the target column."
                        ),
                        param="value",
                        got=None,
                        expected=other,
                    )
                object.__setattr__(self, "value", other[0])
            else:
                if self.value == self.by:
                    raise UsageError(
                        title="Target column matches group column",
                        detail=f"value={self.value!r} cannot be the same column as by={self.by!r}.",
                        param="value",
                        got=self.value,
                    )
                _require_columns(self.targets, [self.by, self.value], "targets")

        if self.data is None:
            if self.area is not None:
                raise UsageError(
                    title="area= needs data=",
                    detail="Without data=, area keys come from the model's area= column.",
                    param="area",
                    got=self.area,
                )
        else:
            needed = [self.pop_size]
            if self.area is not None:
                needed.append(self.area)
            if grouped:
                assert self.by is not None
                needed.append(self.by)
            if self.est_size is not None:
                needed.append(self.est_size)
            _require_columns(self.data, needed, "data")


@dataclass(frozen=True)
class Independent:
    """Independent area effects: the standard Fay-Herriot model."""


@dataclass(frozen=True)
class AR1:
    """Area effect plus an AR(1) area-by-time effect (Rao-Yu); needs fh(time=...).

    Periods are taken in sorted order and treated as equally spaced.
    """


@experimental
@dataclass(frozen=True)
class Dynamic:
    """Area effect multiplied by rho each period, plus an AR(1) effect that starts at zero.

    Needs fh(time=...). Unlike in `AR1`, rho has no bound: at 1 the area effect is
    constant and the time effect is a random walk. fh() warns when an estimated rho is
    clearly above 1. Periods are taken in sorted order and treated as equally spaced.

    Parameters
    ----------
    rho
        Value to fix rho at, such as 1 for the random walk. None estimates it.
    """

    rho: float | None = None

    def __post_init__(self):
        if self.rho is None:
            return
        from svy.errors import UsageError

        number = isinstance(self.rho, (int, float)) and not isinstance(self.rho, bool)
        if not number or not math.isfinite(self.rho):
            raise UsageError(
                title="rho must be a finite number",
                detail=f"Got {self.rho!r}.",
                param="rho",
                got=self.rho,
                expected="a finite number, or None to estimate it",
            )


@dataclass(frozen=True)
class SAR:
    """Simultaneous autoregressive area effects, u = rho W u + v.

    W, the proximity matrix, is row-standardised at fit time so rho lies in (-1, 1).
    Every fitted area needs a neighbour.

    Parameters
    ----------
    proximity
        How W is built: `ContiguityProx`, `NearestProx`, `DistanceProx` or
        `PairsProx`.
    """

    proximity: Prox

    def __post_init__(self):
        from svy.errors import UsageError
        from svy_sae.proximity import _TYPES

        if not isinstance(self.proximity, _TYPES):
            raise UsageError(
                title="SAR needs a proximity",
                detail=f"Got {type(self.proximity).__name__}.",
                param="proximity",
                hint=(
                    "SAR(ContiguityProx(rule='rook')), SAR(NearestProx(x='lon', y='lat', k=5)), "
                    "or SAR(PairsProx(neighbors=pairs, area='a', neighbor='b'))."
                ),
            )


def _require_columns(frame: pl.DataFrame, cols: list[str], name: str) -> None:
    import polars as pl

    from svy.errors import UsageError

    if not isinstance(frame, pl.DataFrame):
        raise UsageError(
            title=f"{name} must be a DataFrame",
            detail=f"{name} is {type(frame).__name__}.",
            param=name,
        )
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise UsageError(
            title=f"Missing columns in {name}",
            detail=f"{name} has no column {missing}.",
            param=name,
            got=frame.columns,
            expected=cols,
        )


class _IndicatorType(EnumType):
    # Completion in notebooks reads this; by default it lists the methods of str instead.
    def __dir__(cls):
        return ["FGT", "Custom", *cls._member_names_]


@unique
class Indicator(StrEnum, metaclass=_IndicatorType):
    """The indicators of `UnitLevel.ebp`.

    - `MEAN`, `MEDIAN`, `GINI` and `QSR` are passed as they are.
    - `FGT(line=...)` gives the poverty measures. The `POVERTY_*` members are their names
      in the results.
    - `Custom(fn, label=...)` names what a function of your own returns.
    """

    MEAN = "Mean"
    MEDIAN = "Median"

    # Foster-Greer-Thorbecke (FGT) indices
    POVERTY_HEADCOUNT = "Poverty Headcount"  # FGT0: Proportion of poor
    POVERTY_GAP = "Poverty Gap"  # FGT1: Average normalized gap
    POVERTY_SEVERITY = "Poverty Severity"  # FGT2: Squared gap

    GINI = "Gini Coefficient"
    QSR = "Quintile Share Ratio"  # S80/S20

    def __str__(self):
        return self.value

    @nonmember
    @dataclass(frozen=True)
    class FGT:
        """Foster-Greer-Thorbecke poverty measures for `UnitLevel.ebp`, at one poverty line.

        Parameters
        ----------
        line
            The poverty line in the units of the outcome, or a function of the sampled
            outcomes that returns it. The MSE takes the line as known, so it leaves out
            the sampling error of a line computed from the sample.
        alpha
            One or several numbers from 0 up, the power of the shortfall. 0 gives the
            headcount, the share of units below the line; 1 the gap, the average shortfall
            as a share of the line; and 2 the severity, the average squared shortfall.
        label
            Names in the results, one per alpha. By default "Poverty Headcount", "Poverty
            Gap" and "Poverty Severity", or "FGT(1.5)" for an alpha of 1.5.
        """

        line: float | Callable[[np.ndarray], float]
        alpha: float | Sequence[float] = (0, 1, 2)
        label: str | Sequence[str] | None = None

        def __post_init__(self):
            from svy.errors import UsageError

            given = list(self.alpha) if isinstance(self.alpha, Iterable) else [self.alpha]
            if not given or not all(isinstance(a, Real) and 0 <= a < math.inf for a in given):
                raise UsageError(
                    title="Invalid alpha",
                    detail=f"alpha is {self.alpha!r}.",
                    param="alpha",
                    got=self.alpha,
                    expected="numbers from 0 up: 0 for the headcount, 1 for the gap, 2 for the severity",
                )
            object.__setattr__(self, "alpha", tuple(float(a) for a in given))
            if self.label is not None:
                label = (self.label,) if isinstance(self.label, str) else tuple(self.label)
                if len(label) != len(given) or not all(isinstance(v, str) and v for v in label):
                    raise UsageError(
                        title="FGT needs one label per alpha",
                        detail=f"alpha has {len(given)} value(s) and label is {self.label!r}.",
                        param="label",
                        got=self.label,
                        expected=f"{len(given)} name(s)",
                    )
                object.__setattr__(self, "label", label)
            if not callable(self.line):
                object.__setattr__(self, "line", self._checked(self.line))

        def _measures(self) -> list[tuple[str, float]]:
            """Name in the results and alpha of each measure."""
            alpha = cast("tuple[float, ...]", self.alpha)
            names = self.label or [options.FGT_NAME.get(a, f"FGT({a:g})") for a in alpha]
            return list(zip(names, alpha, strict=True))

        def _line_for(self, y: np.ndarray) -> float:
            return self._checked(self.line(y)) if callable(self.line) else self.line

        def _checked(self, value) -> float:
            from svy.errors import UsageError

            try:
                line = float(value)
            except (TypeError, ValueError):
                line = math.nan
            # Shortfalls are divided by the line; the headcount only compares with it.
            if math.isfinite(line) and (line > 0 or set(self.alpha) == {0.0}):
                return line
            raise UsageError(
                title="Invalid poverty line",
                detail=f"The line is {value!r}.",
                param="line",
                got=value,
                expected="a finite number, positive unless alpha is 0",
            )

    @nonmember
    @dataclass(frozen=True)
    class Custom:
        """A function of your own for `UnitLevel.ebp`, with the names of what it returns.

        Parameters
        ----------
        fn
            Called as any function in `indicators`, with the simulated outcomes, their mask
            and the number of units per area. It returns one value per area, or a tuple of
            several such arrays.
        label
            Names in the results, one per array.
        """

        fn: Callable
        label: str | Sequence[str]

        def __post_init__(self):
            from svy.errors import UsageError

            if not callable(self.fn):
                raise UsageError(
                    title="Indicator.Custom needs a function",
                    detail=f"fn is {self.fn!r}.",
                    param="fn",
                    got=self.fn,
                    expected="a function of (y, mask, n)",
                )
            label = (self.label,) if isinstance(self.label, str) else tuple(self.label)
            if not label or not all(isinstance(v, str) and v for v in label):
                raise UsageError(
                    title="Indicator.Custom needs a label",
                    detail=f"label is {self.label!r}.",
                    param="label",
                    got=self.label,
                    expected="one name per value that the function returns",
                )
            object.__setattr__(self, "label", label)
