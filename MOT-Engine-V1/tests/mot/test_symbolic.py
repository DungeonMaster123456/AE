"""Tests for symbolic algebra, calculus and solving."""

import pytest
import sympy as sp

from ae.mot.engine import MOTEngine


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


def test_simplify_trig(engine: MOTEngine) -> None:
    r = engine.simplify("sin(x)**2 + cos(x)**2")
    assert r.success
    assert r.kind.value in ("exact", "symbolic")
    assert str(r.value) == "1"
    assert r.metadata.is_exact is True


def test_expand(engine: MOTEngine) -> None:
    r = engine.expand("(x + 1)**3")
    assert r.success
    assert "x**3" in r.display or "x**3" in str(r.value)


def test_factor(engine: MOTEngine) -> None:
    r = engine.factor("x**2 - 1")
    assert r.success
    assert "(x - 1)" in r.display or "(x-1)" in r.display.replace(" ", "")


def test_differentiate(engine: MOTEngine) -> None:
    r = engine.differentiate("x**3", "x")
    assert r.success
    assert str(r.value) == "3*x**2"


def test_differentiate_order(engine: MOTEngine) -> None:
    r = engine.differentiate("x**4", "x", order=2)
    assert r.success
    assert str(r.value) == "12*x**2"


def test_integrate_indefinite(engine: MOTEngine) -> None:
    r = engine.integrate("2*x", "x")
    assert r.success
    assert "x**2" in str(r.value)


def test_integrate_definite(engine: MOTEngine) -> None:
    r = engine.integrate("x", "x", definite=True, lower=0, upper=1)
    assert r.success
    assert float(r.value) == pytest.approx(0.5)


def test_solve_quadratic(engine: MOTEngine) -> None:
    r = engine.solve("x**2 - 4", "x")
    assert r.success
    sols = r.value
    assert isinstance(sols, list)
    # solutions should contain -2 and 2
    flat = []
    for s in sols:
        if isinstance(s, dict):
            flat.extend(s.values())
        else:
            flat.append(s)
    assert any(abs(float(v) - 2) < 1e-9 for v in flat)
    assert any(abs(float(v) + 2) < 1e-9 for v in flat)


def test_solve_system(engine: MOTEngine) -> None:
    r = engine.solve(["x + y - 3", "x - y - 1"], ["x", "y"])
    assert r.success
    assert r.value is not None


def test_limit(engine: MOTEngine) -> None:
    r = engine.calculus.limit("sin(x)/x", "x", 0)
    assert r.success
    assert float(r.value) == pytest.approx(1.0)


def test_series(engine: MOTEngine) -> None:
    r = engine.calculus.series("exp(x)", "x", 0, order=4)
    assert r.success
    assert "x**3" in str(r.value) or "x**3" in r.display