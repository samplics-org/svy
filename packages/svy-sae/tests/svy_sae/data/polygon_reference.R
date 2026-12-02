# Reference values for test_sar_polygons.py: contiguity from spdep 1.4 (poly2nb), shared
# border lengths from sf 1.1. Run from the repo root: Rscript tests/svy_sae/data/polygon_reference.R
#
# The North Carolina counties shipped with sf, projected to NC State Plane (metres).
suppressMessages({library(sf); library(spdep)})
dir <- "tests/svy_sae/data"
nc <- st_transform(st_read(system.file("gpkg/nc.gpkg", package = "sf"), quiet = TRUE), 32119)
nc <- nc[, c("FIPS", "NAME")]
gpkg <- file.path(dir, "nc_counties.gpkg")
unlink(gpkg)
st_write(nc, gpkg, quiet = TRUE)

g <- st_geometry(nc)
rows <- list()
for (rule in c("queen", "rook")) {
  nb <- poly2nb(nc, queen = rule == "queen")
  i <- rep(seq_along(nb), card(nb))
  j <- unlist(nb)
  border <- mapply(function(a, b) {
    as.numeric(sum(st_length(st_intersection(st_boundary(g[a]), st_boundary(g[b])))))
  }, i, j)
  rows[[rule]] <- data.frame(rule = rule, area = nc$FIPS[i], neighbor = nc$FIPS[j],
                             border = border)
}
write.csv(do.call(rbind, rows), file.path(dir, "polygon_reference.csv"), row.names = FALSE)
