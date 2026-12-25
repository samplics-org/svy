"""Result rows shared by the area-level estimators."""

import numpy as np

from svy_sae.results import FixedEffect, SAEPred


def fixed_effects(names, beta, se) -> list[FixedEffect]:
    from scipy import stats

    rows = []
    for name, val, s in zip(names, beta, se):
        z = val / s if s > 0 else 0
        rows.append(
            FixedEffect(
                term=name,
                est=float(val),
                se=float(s),
                t_score=float(z),
                p_value=float(2 * (1 - stats.norm.cdf(abs(z)))),
                lci=float(val - 1.96 * s),
                uci=float(val + 1.96 * s),
            )
        )
    return rows


def predictions(rows) -> list[SAEPred]:
    """`rows` are (area, estimate, mse, in_sample), with the period last for panels."""
    out = []
    for area_id, val, m, in_sample, *period in rows:
        val, m = float(val), float(m)
        rmse = np.sqrt(m)
        out.append(
            SAEPred(
                area=area_id,
                pred=val,
                mse=m,
                cv=float(rmse / val) if val != 0 else None,
                lci=float(val - 1.96 * rmse),
                uci=float(val + 1.96 * rmse),
                in_sample=in_sample,
                time=period[0] if period else None,
            )
        )
    return out
