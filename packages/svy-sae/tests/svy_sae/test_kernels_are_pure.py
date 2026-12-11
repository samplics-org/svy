"""Kernels take and return arrays only, so they can be reused outside this package."""

import ast

from pathlib import Path

import pytest


KERNELS = Path(__file__).parents[2] / "src" / "svy_sae" / "kernels"
ALLOWED = {
    "__future__",
    "collections",
    "concurrent",
    "dataclasses",
    "functools",
    "importlib",
    "itertools",
    "logging",
    "math",
    "os",
    "typing",
    "warnings",
    "jax",
    "jaxlib",
    "numpy",
    "scipy",
    "tqdm",
}


def _imports(path: Path) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            found.add(node.module)
    return found


@pytest.mark.parametrize(
    "path", sorted(KERNELS.rglob("*.py")), ids=lambda p: str(p.relative_to(KERNELS))
)
def test_kernel_imports_only_numerical_libraries(path):
    outside = {
        m
        for m in _imports(path)
        if m.split(".")[0] not in ALLOWED and not m.startswith("svy_sae.kernels")
    }
    assert not outside, f"{path.name} imports {sorted(outside)}"
