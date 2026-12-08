"""Integration tests for the MOTEngine façade."""

import pytest

from ae.mot import MOTEngine, ResultKind
from ae.mot.core.errors import UnsupportedOperationError


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


def test_compute_dispatch(engine: MOTEngine) -> None:
    r = engine.compute(
        "symbolic",
        "simplify",
        {"expression": "sin(x)**2 + cos(x)**2"},
    )
    assert r.success
    assert str(r.value) == "1"


def test_compute_unknown_domain(engine: MOTEngine) -> None:
    with pytest.raises(UnsupportedOperationError):
        engine.compute("astrology", "predict", {})


def test_compute_unknown_operation(engine: MOTEngine) -> None:
    with pytest.raises(UnsupportedOperationError):
        engine.compute("symbolic", "teleport", {"expression": "x"})


def test_metadata_present(engine: MOTEngine) -> None:
    r = engine.simplify("x + 0")
    assert r.metadata.computation_id
    assert r.metadata.domain == "symbolic"
    assert r.metadata.execution_time_ms >= 0
    assert "mot_version" in r.metadata.reproducibility


def test_result_to_dict(engine: MOTEngine) -> None:
    r = engine.evaluate("2 + 2", {})
    d = r.to_dict()
    assert d["success"] is True
    assert "metadata" in d
    assert d["kind"] in ("numerical", "exact", "approximate")