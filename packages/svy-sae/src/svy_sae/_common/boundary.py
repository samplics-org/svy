"""Warnings for a bootstrap MSE simulated from variance parameters at the edge of their range."""

import warnings

from pathlib import Path

from svy.errors import ModelWarning
from svy_sae.results import BOUNDARY_TOL


_PACKAGE_DIR = str(Path(__file__).parents[1])

#: |rho| above this counts as the end of its range.
_RHO_LIMIT = 0.99

# Only where that MSE exists and was checked at zero: it diverges with SAR effects.
USE_ANALYTICAL = "mse='analytical' is usually closer to the truth here."


def warn_zero_area_variance(ratio: float, measure: str, hint: str) -> bool:
    """Warn if the area variance is estimated at zero, and say whether it is."""
    if ratio >= BOUNDARY_TOL:
        return False
    warnings.warn(
        ModelWarning(
            title="Bootstrap MSE unreliable: area variance estimated at zero",
            detail=(
                f"{measure} is {ratio:.2g}, so the bootstrap simulates areas without effects "
                "and its MSE is likely too small. More replicates do not help."
            ),
            hint=hint,
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    return True


def warn_rho_at_limit(rho: float) -> None:
    if abs(rho) <= _RHO_LIMIT:
        return
    warnings.warn(
        ModelWarning(
            title="Bootstrap MSE unreliable: spatial correlation estimated at its limit",
            detail=(
                f"rho is {rho:.3f}, the end of its range. The bootstrap takes it as the "
                "truth, so its MSE is likely too small."
            ),
            hint="Check the proximity, or compare with random=Independent().",
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
