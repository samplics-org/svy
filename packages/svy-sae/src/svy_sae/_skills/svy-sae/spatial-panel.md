# `fh(random=...)`: spatial and panel models

If you have not read [SKILL.md](SKILL.md) and [area.md](area.md), read them
first: these are Fay-Herriot models with other area effects, and the other
arguments of `fh` work as described there.

| `random=` | Model | Needs |
| --------- | ----- | ----- |
| `Independent()` (default) | standard Fay-Herriot | |
| `SAR(proximity)` | area effects correlated between neighbours | a proximity |
| `AR1()` | panel, Rao-Yu: an area effect plus an AR(1) effect over time | `time=`, 3+ periods |
| `Dynamic()` | panel where the area effect can grow or fade; `Dynamic(rho=1)` is a random walk; experimental | `time=`, 2+ periods |

What they do not do yet; each of these raises:

| | `SAR` | `AR1`, `Dynamic` |
| --- | --- | --- |
| Areas without a direct estimate in `pop_data` | no | no |
| `transformation=` | yes, with `mse="bootstrap"` | no |
| `benchmark=` | yes, with `mse="bootstrap"` | no |
| Bootstrap MSE | yes | no |
| Diagnostics, findings and plots | no | no |

If the user needs unsampled areas, use the standard model. Fit it also to check
the covariates and residuals (see [results.md](results.md)), since these models
carry no diagnostics.

The examples assume a polars DataFrame `areas`, one row per sampled district with
`district`, `est`, `var_direct`, `urban`, `hhsize`, `educ`, `lon` and `lat`, and
`panel`, the same with one row per district and `year`.

## Spatial

```python
import polars as pl

from svy_sae import AR1, SAR, AreaLevel, ContiguityProx, DistanceProx, NearestProx, PairsProx
from svy_sae import Dynamic, Independent, compare

model = dict(y="est", x=["urban", "hhsize", "educ"], area="district", variance="var_direct")

near = NearestProx(x="lon", y="lat", k=4, lonlat=True)
spatial = AreaLevel(areas).fh(**model, random=SAR(near))

rho = spatial.component("rho_spatial")
print(rho.est, rho.se)
spatial.to_polars("neighbors")  # the pairs used

standard = AreaLevel(areas).fh(**model, random=Independent())
compare(standard, spatial, labels=["standard", "spatial"])  # aic, mean_cv, ...
```

| Proximity | Neighbours are |
| --------- | -------------- |
| `ContiguityProx(geometry=, rule="queen")` | polygons that touch; `rule="rook"` needs a shared border; `islands="nearest"` links polygons without neighbours. Needs `svy-sae[spatial]` and a geometry column |
| `NearestProx(x=, y=, k=)` | the `k` nearest areas, from one point per area |
| `DistanceProx(x=, y=, distance=)` | all areas within `distance` (km with `lonlat=True`) |
| `PairsProx(neighbors=, area=, neighbor=)` | the pairs listed in a frame, one row per direction |

- Their columns are read from the frame given to `AreaLevel`, not from
  `pop_data`; `PairsProx` carries its own frame.
- `lonlat=True` for coordinates in degrees; without it they are taken as plane
  coordinates.
- Every area needs a neighbour, or `fh` raises. `prox.pairs(frame,
  area="district")` shows the pairs before fitting (not for `PairsProx`).
- `prox.show_matrix(frame, area="district")` returns the first five areas of W,
  whose rows sum to one; pass `areas=[...]` to choose them or `n=None` for all.
  `PairsProx` takes no frame: `pairs.show_matrix(areas=[...])`.
- `Proximity("nearest", x="lon", y="lat", k=4)` builds the same objects from the
  method's name.
- Keep the spatial model when `rho` is clearly different from zero and the AIC
  is lower; otherwise use the standard one.

## Panel

```python
rao_yu = AreaLevel(panel).fh(**model, time="year", random=AR1())
rao_yu.to_polars("predictions")  # one row per area and period, in column `time`
rao_yu.to_polars("variance_components")  # area, area_time and rho_time

walk = AreaLevel(panel).fh(**model, time="year", random=Dynamic(rho=1))
```

- Every area needs a row in every period; `fh` raises otherwise. Periods are
  sorted and taken as equally spaced.
- The sampling errors are taken as independent between periods. If the survey
  follows the same units, tell the user that this does not hold.
- A warning that rho is above 1 means that areas move apart over time; read its
  hint before reporting the estimates.
