"""Tests for optimization."""

import pytest

from ae.mot.engine import MOTEngine


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


def test_minimize_quadratic(engine: MOTEngine) -> None:
    # Minimise (x - 3)**2 → optimum at x=3
    r = engine.minimize("(x - 3)**2", ["x"], [0.0])
    assert r.success
    assert r.value["success"] is True
    assert r.value["x"][0] == pytest.approx(3.0, abs=1e-5)
    assert r.value["fun"] == pytest.approx(0.0, abs=1e-8)


def test_minimize_rosenbrock(engine: MOTEngine) -> None:
    # Classic Rosenbrock: (1-x)**2 + 100*(y-x**2)**2
    r = engine.minimize(
        "(1 - x)**2 + 100*(y - x**2)**2",
        ["x", "y"],
        [0.0, 0.0],
        method="BFGS",
    )
    assert r.success
    assert r.value["x"][0] == pytest.approx(1.0, abs=1e-4)
    assert r.value["x"][1] == pytest.approx(1.0, abs=1e-4)


def test_least_squares(engine: MOTEngine) -> None:
    # Fit x + y ≈ 3, x - y ≈ 1 → x=2, y=1
    r = engine.optimization.least_squares(
        ["x + y - 3", "x - y - 1"],
        ["x", "y"],
        [0.0, 0.0],
    )
    assert r.success
    assert r.value["x"][0] == pytest.approx(2.0, abs=1e-5)
    assert r.value["x"][1] == pytest.approx(1.0, abs=1e-5)