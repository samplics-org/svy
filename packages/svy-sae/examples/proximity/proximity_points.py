# examples/proximity/proximity_points.py
# Spatial Fay-Herriot with neighbours from district centroids (longitude, latitude).
import numpy as np
import polars as pl

from svy_sae import SAR, AreaLevel, DistanceProx, NearestProx


rng = np.random.default_rng(3)
n = 80
lon, lat = rng.uniform(-5.0, 2.0, n), rng.uniform(42.0, 48.0, n)
smooth = np.sin(lon) + np.cos(lat / 2)
z, var = rng.normal(size=n), rng.uniform(0.2, 0.6, n)
data = pl.DataFrame(
    {
        "district": [f"D{i:02d}" for i in range(n)],
        "lon": lon,
        "lat": lat,
        "z": z,
        "var": var,
        "est": 2 + z + smooth + rng.normal(size=n) * np.sqrt(var),
    }
)

# The 5 nearest by great-circle distance, each counting equally; or all districts
# within 120 km, closer ones counting more (1 / distance).
knn = NearestProx(x="lon", y="lat", k=5, lonlat=True)
band = DistanceProx(x="lon", y="lat", distance=120, lonlat=True, by="inverse_distance")
print(band.pairs(data, area="district").group_by("area").len().describe())

for prox in (knn, band):
    res = AreaLevel(data).fh(y="est", x="z", area="district", variance="var", random=SAR(prox))
    rho = res.component("rho_spatial")
    print(f"{res.model_type}\n  rho = {rho.est:.2f} (SE {rho.se:.2f})   AIC {res.stats.aic:.1f}")
