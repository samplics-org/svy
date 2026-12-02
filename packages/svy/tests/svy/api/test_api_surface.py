"""Any change to the public surface, additions included, must come with a regenerated snapshot."""

import importlib.util
import json
import sys

from pathlib import Path

import pytest


_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "api_surface.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("api_surface", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _changed(old: dict, new: dict) -> list[str]:
    return sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))


@pytest.mark.skipif(not _SCRIPT.exists(), reason="scripts/ not shipped in sdist")
def test_surface_matches_snapshot():
    script = _load_script()
    current = json.loads(script.render())
    recorded = json.loads(script.SNAPSHOT.read_text())

    namespaces = _changed(recorded["namespaces"], current["namespaces"])
    objects = _changed(recorded["objects"], current["objects"])

    assert not namespaces and not objects, (
        "the public API changed; review it, then run scripts/api_surface.py and commit "
        f"surface.json\n  namespaces: {namespaces}\n  objects: {objects}"
    )
