# src/svy/imputation/_linearize.py
"""How estimates move with the weights of the respondents behind their imputed values.

* The reverse approach of Fay (1991) and Shao and Steel (1999), as in Haziza and Rao (2006):
  the variance over samples, given who responds, comes first.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import NamedTuple

import numpy as np

from svy.imputation._impute import Imputer


#: From the rows of takers and donors of a cell, one block of takers at a time: their positions, a
#: number for each, and the group that the takers with each number (rows) are in with the value of
#: each donor (columns), -1 for none.
Members = Callable[[np.ndarray, np.ndarray], Iterator[tuple[np.ndarray, ...]]]

AT_ONCE = 4_000_000  # numbers in the arrays that pair takers with the donors' values


class Statistic(NamedTuple):
    """Estimates whose scores are ``weight * terms @ coef`` on the rows of their group.

    The terms are 1 and y, and with an x also x, xy, y² and x², each less its origin. With
    ``levels``, y holds codes and the terms are the indicators of each.
    """

    y: np.ndarray
    x: np.ndarray | None
    coef: np.ndarray  # estimates by terms
    group: np.ndarray  # of each estimate
    levels: int = 0
    origin: tuple[float, float] = (0.0, 0.0)

    def at(self, rows: np.ndarray, which: np.ndarray, **value: np.ndarray) -> np.ndarray:
        """The scores per unit of weight, with a ``y`` or ``x`` other than the rows' own."""
        coef = self.coef[which]
        y = value.get("y", self.y[rows])
        if self.levels:
            return np.where(y[:, None] >= 0, coef[:, y].T, 0.0)
        y = y - self.origin[0]
        terms = [np.ones(len(rows)), y]
        if self.x is not None:
            x = value.get("x", self.x[rows]) - self.origin[1]
            terms += [x, x * y, y * y, x * x]
        return np.column_stack(terms) @ coef.T

    def scores(self, group: np.ndarray, weight: np.ndarray) -> np.ndarray:
        out = np.zeros((len(group), len(self.coef)), order="F")
        for rows, which in self.by_group(group):
            out[np.ix_(rows, which)] = weight[rows, None] * self.at(rows, which)
        return out

    def by_group(self, group: np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """The positions in ``group`` of the rows of each group, and its estimates."""
        order = np.argsort(group, kind="stable")
        found = group[order]
        for g in np.unique(self.group):
            a, b = np.searchsorted(found, [g, g + 1])
            yield order[a:b], np.flatnonzero(self.group == g)


class Donors:
    """The respondents behind the imputed values of one variable.

    In the methods, ``roles`` says whether the variable is the ``y`` or the ``x`` of the
    statistic, or both, and ``members`` is given when it decides the group of a row.
    """

    def __init__(self, imputer: Imputer, weight: np.ndarray) -> None:
        scope, rows = imputer._scope, imputer._rows
        self.record = imputer.record
        self.rows, self.takers = scope[rows.donors], scope[rows.takers]
        self.drawn = scope[imputer._source[rows.takers]]
        self._imputer = imputer
        self._cell, self._taker_cell = rows.donor_cell, rows.taker_cell
        self._w, self._taker_w = weight[self.rows], weight[self.takers]
        self._n_cells = len(imputer._coef)
        total = np.bincount(self._cell, self._w, self._n_cells)
        self._total = np.where(total > 0, total, 1.0)

    @property
    def smooth(self) -> bool:
        """Whether the values come from a model, so only move a little with the weights."""
        return not self._imputer._from_donors

    def _mean(self, value: np.ndarray) -> np.ndarray:
        """The weighted mean over the donors of each cell."""
        return np.bincount(self._cell, self._w * value, self._n_cells) / self._total

    def _sum(self, value: np.ndarray, takers: np.ndarray) -> np.ndarray:
        """The weighted total over these takers of each cell."""
        cell = self._taker_cell[takers]
        return np.bincount(cell, self._taker_w[takers] * value, self._n_cells)

    # ── The scores the donors add ──────────────────────────────────────────

    def scores(
        self, stat: Statistic, group: np.ndarray, roles: Sequence[str], members: Members | None
    ) -> np.ndarray:
        """What each donor adds to the scores, one column per estimate."""
        out = np.zeros((len(self.rows), len(stat.coef)), order="F")
        nodes, basis = self._nodes(stat, roles)
        if members is not None:
            for rows, takers, first, at, share in self._cells():
                moved = self._by_value(stat, roles, members, takers, first, nodes, basis)
                size = self._w[rows, None] / self._total[self._cell[rows[0]]]
                out[rows] = size * (moved - share @ moved)[at]
            return out
        for takers, which in stat.by_group(group[self.takers]):
            if self.smooth:
                parts = self._slopes(stat, roles, takers, which)
            else:
                parts = self._at_nodes(stat, roles, nodes, takers, which)
            for j, part in zip(which, np.moveaxis(parts, 2, 0)):
                if self.smooth:
                    out[:, j] = self._through_model(part, takers)
                    continue
                sums = np.column_stack([self._sum(p, takers) for p in part.T])
                moved = (basis * sums[self._cell]).sum(axis=1)
                size = self._w / self._total[self._cell]
                out[:, j] = size * (moved - self._mean(moved)[self._cell])
        return out

    def _through_model(self, part: np.ndarray, takers: np.ndarray) -> np.ndarray:
        """As the donors move the coefficients, and the residuals drawn from them."""
        rows = self._imputer._rows
        z, residual = self._imputer._fitted
        to = rows.takers[takers]
        basis = self._imputer._basis[self._taker_cell[takers]]
        taker_z = np.einsum("ij,ijk->ik", rows.x[to], basis)
        slope = np.column_stack([self._sum(part[:, 0] * k, takers) for k in taker_z.T])
        lever = np.ones_like(z) if self.record.method == "ratio" else z
        out = residual * (lever * slope[self._cell]).sum(axis=1)
        if self.record.add_residual:
            spread = residual**2 - self._mean(residual**2)[self._cell]
            out += spread * (self._sum(part[:, 1], takers) / self._total)[self._cell]
        return self._w * out

    # ── A score as a function of the imputed value ─────────────────────────

    def _nodes(self, stat: Statistic, roles: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
        """Values at which to take a score, and what combines them into the score at the value
        of each donor: each level, or three points of a quadratic."""
        if not roles:
            return np.zeros(1), np.ones((len(self.rows), 1))
        value = (stat.y if "y" in roles else stat.x)[self.rows]  # type: ignore[index]
        if stat.levels:
            nodes = np.arange(stat.levels)
            return nodes, (value[:, None] == nodes).astype(float)
        middle = value.mean() if value.size else 0.0
        unit = np.abs(value - middle).max(initial=0.0) or 1.0
        t = (value - middle) / unit
        basis = np.column_stack([t * (t - 1) / 2, 1 - t * t, t * (t + 1) / 2])
        return middle + unit * np.array([-1.0, 0.0, 1.0]), basis

    def _at_nodes(
        self,
        stat: Statistic,
        roles: Sequence[str],
        nodes: np.ndarray,
        takers: np.ndarray,
        which: np.ndarray,
    ) -> np.ndarray:
        """The takers' scores at each node, by taker, node and estimate."""
        rows = self.takers[takers]
        given = (dict.fromkeys(roles, np.full(len(rows), node)) for node in nodes)
        return np.stack([stat.at(rows, which, **value) for value in given], axis=1)

    def _slopes(
        self, stat: Statistic, roles: Sequence[str], takers: np.ndarray, which: np.ndarray
    ) -> np.ndarray:
        """The slope and half the curvature of the takers' scores where their value is expected."""
        at = self._imputer._rows.takers[takers]
        expected = self._imputer._value[at] - self._imputer._noise[at]
        step = np.abs(self._imputer._fitted[1]).max(initial=0.0) or 1.0
        low, mid, high = (
            stat.at(self.takers[takers], which, **dict.fromkeys(roles, expected + k * step))
            for k in (-1, 0, 1)
        )
        slope, curve = (high - low) / (2 * step), (high + low - 2 * mid) / (2 * step**2)
        return np.stack([slope, curve], axis=1)

    # ── When the variable decides the group ────────────────────────────────

    def _cells(self) -> Iterator[tuple[np.ndarray, ...]]:
        """The donors and the takers of each cell, and its distinct values: a donor with each,
        which of them each donor has, and their shares of the weight."""
        order = self._imputer._order[self._imputer._rows.donors]
        by_cell = np.argsort(self._taker_cell, kind="stable")
        for c in np.unique(self._taker_cell):
            rows = np.arange(*np.searchsorted(self._cell, [c, c + 1]))
            a, b = np.searchsorted(self._taker_cell[by_cell], [c, c + 1])
            _, first, at = np.unique(order[rows], return_index=True, return_inverse=True)
            share = np.bincount(at, self._w[rows]) / self._total[c]
            yield rows, by_cell[a:b], rows[first], at, share

    def _by_value(
        self,
        stat: Statistic,
        roles: Sequence[str],
        members: Members,
        takers: np.ndarray,
        donors: np.ndarray,
        nodes: np.ndarray,
        basis: np.ndarray,
    ) -> np.ndarray:
        """The takers' total score if all had the value of each donor, by donor and estimate."""
        out = np.zeros((len(donors), len(stat.coef)))
        for some, number, groups in members(self.takers[takers], self.rows[donors]):
            who = takers[some]
            parts = self._at_nodes(stat, roles, nodes, who, np.arange(len(stat.coef)))
            sums = np.zeros((len(groups), *parts.shape[1:]))
            np.add.at(sums, number, self._taker_w[who, None, None] * parts)
            for v in _blocks(len(donors), len(groups) * len(stat.coef)):
                inside = groups[:, v, None] == stat.group
                out[v] += np.einsum(
                    "uvj,vb,ubj->vj", inside, basis[donors[v]], sums, optimize=True
                )
        return out

    # ── What a finite population correction leaves out ─────────────────────

    def unseen(
        self,
        stat: Statistic,
        group: np.ndarray,
        roles: Sequence[str],
        members: Members | None,
        fraction: np.ndarray,
    ) -> np.ndarray:
        """The covariance of the takers' scores over the values they may have, each row's times
        its ``fraction``."""
        k = len(stat.coef)
        out = np.zeros((k, k))
        size = self._taker_w**2 * fraction[self.takers]
        nodes, basis = self._nodes(stat, roles)
        if members is not None:
            for _, takers, first, _, share in self._cells():
                for some, number, groups in members(self.takers[takers], self.rows[first]):
                    who = takers[some]
                    parts = self._at_nodes(stat, roles, nodes, who, np.arange(k))
                    mean = np.zeros((len(who), k))
                    for v in _blocks(len(first), len(who) * k):
                        score = np.einsum("vb,ibj->ivj", basis[first[v]], parts)
                        score *= groups[number][:, v, None] == stat.group
                        mean += np.einsum("v,ivj->ij", share[v], score)
                        score *= np.sqrt(np.outer(size[who], share[v]))[:, :, None]
                        out += np.tensordot(score, score, ((0, 1), (0, 1)))
                    out -= (size[who, None] * mean).T @ mean
            return out
        spread = self._spread(
            self._imputer._fitted[1][:, None] ** [1, 2] if self.smooth else basis
        )
        x = self._imputer._rows.x[:, 0]
        if self.record.method == "ratio":
            # The variance of its model is proportional to x.
            mean_x = self._mean(x[self._imputer._rows.donors])
            spread = spread * (
                [[1.0, 0.0], [0.0, 0.0]] / np.where(mean_x > 0, mean_x, 1)[:, None, None]
            )
            size = size * x[self._imputer._rows.takers]
        for takers, which in stat.by_group(group[self.takers]):
            if self.smooth:
                parts = self._slopes(stat, roles, takers, which)
            else:
                parts = self._at_nodes(stat, roles, nodes, takers, which)
            cell = self._taker_cell[takers]
            out[np.ix_(which, which)] += np.einsum(
                "i,iaj,iab,ibk->jk", size[takers], parts, spread[cell], parts, optimize=True
            )
        return out

    def _spread(self, basis: np.ndarray) -> np.ndarray:
        """The covariance of the columns of ``basis`` over the donors of each cell."""
        means = np.column_stack([self._mean(b) for b in basis.T])
        products = np.array([[self._mean(a * b) for b in basis.T] for a in basis.T])
        return np.moveaxis(products, 2, 0) - means[:, :, None] * means[:, None, :]


def _blocks(n: int, each: int) -> Iterator[slice]:
    """``n`` positions in blocks, at ``each`` numbers a position."""
    step = max(1, AT_ONCE // max(1, each))
    return (slice(a, a + step) for a in range(0, n, step))
