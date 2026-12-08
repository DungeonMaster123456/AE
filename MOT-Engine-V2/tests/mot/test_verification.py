"""Tests for verification utilities."""

import pytest
import numpy as np

from ae.mot.engine import MOTEngine


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


def test_residual_pass(engine: MOTEngine) -> None:
    # x**2 - 4 at x=2 should be ~0
    r = engine.verify_residual("x**2 - 4", {"x": 2.0})
    assert r.success
    assert r.value["passed"] is True
    assert abs(r.value["residual"]) < 1e-10


def test_residual_fail(engine: MOTEngine) -> None:
    r = engine.verify_residual("x**2 - 4", {"x": 3.0}, tol=1e-8)
    assert r.success
    assert r.value["passed"] is False


def test_classify_exact_integer(engine: MOTEngine) -> None:
    r = engine.verification.classify_exactness(42)
    assert r.success
    assert r.value["is_exact"] is True


def test_classify_float(engine: MOTEngine) -> None:
    r = engine.verification.classify_exactness(3.14159)
    assert r.success
    assert r.value["is_exact"] is False


def test_cross_check_inverse(engine: MOTEngine) -> None:
    a = [[4.0, 7.0], [2.0, 6.0]]
    inv_r = engine.matrix.inverse(a)
    assert inv_r.success
    check = engine.verification.cross_check_matrix_inverse(a, inv_r.value.tolist())
    assert check.success
    assert check.value["passed"] is True