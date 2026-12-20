from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement


def test_each_runtime_pin_applies_once_and_is_installed():
    """Per-Python splits (e.g. numpy, scikit-learn) must leave exactly one active pin per package,
    and that pin must be what CI actually installed on this interpreter."""
    active = {}
    for line in (Path(__file__).parent.parent / "requirements.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        req = Requirement(line)
        if req.marker is None or req.marker.evaluate():
            assert req.name not in active, f"{req.name} has more than one active pin"
            active[req.name] = req
    assert {"fastapi", "uvicorn", "scikit-learn", "numpy"} <= active.keys()
    for name, req in active.items():
        assert version(name) in req.specifier, f"{name} {version(name)} != {req.specifier}"
