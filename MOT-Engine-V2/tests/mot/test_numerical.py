"""Tests for numerical operations."""

import pytest

from ae.mot.engine import MOTEngine


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


def test_evaluate(engine: MOTEngine) -> None:
    r = engine.evaluate("x**2 + 1", {"x": 3.0})
    assert r.success
    assert r.value == pytest.approx(10.0)


def test_root_brentq(engine: MOTEngine) -> None:
    r = engine.numerical.root("x**2 - 2", "x", bracket=(0.0, 2.0))
    assert r.success
    assert r.value == pytest.approx(2**0.5, rel=1e-6)


def test_numerical_integral(engine: MOTEngine) -> None:
    r = engine.numerical.numerical_integral("x**2", "x", 0.0, 1.0)
    assert r.success
    assert r.value == pytest.approx(1.0 / 3.0, rel=1e-6)


def test_approximate_pi(engine: MOTEngine) -> None:
    r = engine.numerical.approximate("pi", n_digits=10)
    assert r.success
    assert abs(float(r.value) - 3.1415926535) < 1e-9