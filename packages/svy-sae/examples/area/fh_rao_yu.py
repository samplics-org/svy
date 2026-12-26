# examples/area/fh_rao_yu.py
# Rao-Yu Fay-Herriot on a panel (60 areas x 5 periods) against fitting each period alone.
from pathlib import Path

import polars as pl

from svy_sae import AR1, AreaLevel


DATA_DIR = Path(__file__).parents[2] / "tests" / "svy_sae" / "data"

panel = pl.read_csv(DATA_DIR / "rao_yu_panel.csv")  # area, time, y, x1, x2, vardir
model = dict(y="y", x=["x1", "x2"], area="area", variance="vardir")

ry = AreaLevel(panel).fh(**model, time="time", random=AR1())
print(ry)
print(ry.to_polars("variance_components"))

# The cross-sectional model, one period at a time.
by_period = pl.concat(
    AreaLevel(panel.filter(pl.col("time") == t))
    .fh(**model)
    .to_polars("predictions")
    .select("area", pl.lit(t).alias("time"), fh="pred", mse_fh="mse")
    for t in sorted(panel["time"].unique())
)

compare = (
    ry.to_polars("predictions")
    .select("area", "time", rao_yu="pred", mse_rao_yu="mse")
    .join(by_period, on=["area", "time"])
    .with_columns(mse_ratio=pl.col("mse_rao_yu") / pl.col("mse_fh"))
)
print("\n--- Rao-Yu against one FH per period ---")
print(compare.head(10))
print(compare.group_by("time").agg(pl.col("mse_ratio").mean()).sort("time"))
