# examples/proximity/proximity_polygons.py
# Spatial Fay-Herriot on county polygons kept in the data (needs svy-sae[spatial]).
from pathlib import Path

import numpy as np
import polars_st as st

from svy_sae import SAR, AreaLevel, ContiguityProx, Proximity


DATA_DIR = Path(__file__).parents[2] / "tests" / "svy_sae" / "data"

counties = st.read_file(DATA_DIR / "nc_counties.gpkg")  # FIPS, NAME, geom (metres)

# Area effects: a smooth east-west trend plus independent noise.
rng = np.random.default_rng(5)
n = counties.height
east = counties.select(st.geom("geom").st.centroid().st.x()).to_series().to_numpy() / 1e5
z, var = rng.normal(size=n), rng.uniform(0.2, 0.6, n)
est = 2 + z + np.sin(east / 2) + rng.normal(size=n) * 0.5 + rng.normal(size=n) * np.sqrt(var)
data = counties.with_columns(z=z, var=var, est=est)

# Queen: any shared boundary point; rook: a shared border, here weighted by its length.
queen = ContiguityProx(geometry="geom")
rook = Proximity("contiguity", geometry="geom", rule="rook", by="border_length")
print(rook)
print(rook.pairs(counties, area="FIPS").head(6))  # preview W before fitting

for prox in (queen, rook):
    res = AreaLevel(data).fh(y="est", x="z", area="FIPS", variance="var", random=SAR(prox))
    rho = res.component("rho_spatial")
    print(f"{res.model_type}\n  rho = {rho.est:.2f} (SE {rho.se:.2f})   AIC {res.stats.aic:.1f}")
print(res.to_polars("neighbors").head(3))
