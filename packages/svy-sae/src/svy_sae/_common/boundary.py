"""Warnings for an MSE that rests on variance parameters at the edge of their range."""

import warnings

from pathlib import Path

from svy.errors import ModelWarning
from svy_sae.results import BOUNDARY_TOL


_PACKAGE_DIR = str(Path(__file__).parents[1])

#: |rho| above this counts as the end of its range.
RHO_LIMIT = 0.99

# Only where that MSE exists and was checked at the limit.
USE_ANALYTICAL = "mse='analytical' is usually closer to the truth here."


def warn_zero_area_variance(ratio: float, measure: str, hint: str, double: bool = False) -> bool:
    """Warn if the area variance is estimated at zero, and say whether it is."""
    if ratio >= BOUNDARY_TOL:
        return False
    warnings.warn(
        ModelWarning(
            title="Bootstrap MSE unreliable: area variance estimated at zero",
            detail=(
                f"{measure} is {ratio:.2g}, so the bootstrap simulates areas without effects "
                "and its MSE is likely too small. More replicates do not help."
                + (" The double bootstrap would lower it, so it was left out." if double else "")
            ),
            hint=hint,
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
    return True


def warn_rho_at_limit(rho: float, hint: str) -> None:
    if abs(rho) <= RHO_LIMIT:
        return
    warnings.warn(
        ModelWarning(
            title="Bootstrap MSE unreliable: spatial correlation estimated at its limit",
            detail=(
                f"rho is {rho:.3f}, the end of its range. The bootstrap takes it as the "
                "truth, so its MSE is likely too small."
            ),
            hint=hint,
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )


def warn_sar_near_limits(ratio: float, rho: float) -> None:
    warnings.warn(
        ModelWarning(
            title="Analytical MSE approximate: spatial effects estimated near their limits",
            detail=(
                f"sigma_u^2 is {ratio:.2g} times the median sampling variance and rho is "
                f"{rho:.3f}. The second-order MSE breaks down there, so a simpler one is "
                "reported, which can be too small or too large."
            ),
            hint="Check the covariates and the proximity, or compare with random=Independent().",
        ),
        skip_file_prefixes=(_PACKAGE_DIR,),
    )
