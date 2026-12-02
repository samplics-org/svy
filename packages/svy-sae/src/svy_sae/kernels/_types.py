from collections import namedtuple


OptimizationResult = namedtuple(
    "OptimizationResult",
    [
        "params",
        "hessian_inv",
        "fun",  # loss at the optimum: -2 logL for unit-level fits, -logL for area-level
        "success",
        "message",
    ],
)

OptimizationResult.__str__ = lambda self: (
    f"OptimizationResult(success={self.success}, fun={self.fun}, message={self.message!r})"
)
