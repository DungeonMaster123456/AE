"""Tests for matrix operations."""

import pytest
import numpy as np

from ae.mot.engine import MOTEngine


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


def test_multiply(engine: MOTEngine) -> None:
    a = [[1, 2], [3, 4]]
    b = [[5, 6], [7, 8]]
    r = engine.matrix.multiply(a, b)
    assert r.success
    expected = np.array(a) @ np.array(b)
    np.testing.assert_allclose(r.value, expected)


def test_inverse(engine: MOTEngine) -> None:
    a = [[4, 7], [2, 6]]
    r = engine.matrix.inverse(a)
    assert r.success
    product = np.array(a) @ np.array(r.value)
    np.testing.assert_allclose(product, np.eye(2), atol=1e-8)


def test_determinant(engine: MOTEngine) -> None:
    a = [[1, 2], [3, 4]]
    r = engine.matrix.determinant(a)
    assert r.success
    assert r.value == pytest.approx(-2.0)


def test_eigenvalues(engine: MOTEngine) -> None:
    a = [[2, 0], [0, 3]]
    r = engine.matrix.eigenvalues(a)
    assert r.success
    evs = sorted(r.value["eigenvalues"])
    assert evs[0] == pytest.approx(2.0)
    assert evs[1] == pytest.approx(3.0)


def test_solve_linear(engine: MOTEngine) -> None:
    a = [[3, 1], [1, 2]]
    b = [9, 8]
    r = engine.matrix.solve_linear(a, b)
    assert r.success
    # 3x + y = 9, x + 2y = 8 → x=2, y=3
    assert r.value[0] == pytest.approx(2.0)
    assert r.value[1] == pytest.approx(3.0)


def test_svd(engine: MOTEngine) -> None:
    a = [[1, 2], [3, 4], [5, 6]]
    r = engine.matrix.svd(a)
    assert r.success
    assert "S" in r.value
    assert len(r.value["S"]) == 2


def test_dimension_limit(engine: MOTEngine) -> None:
    big = [[0.0] * 65 for _ in range(65)]
    r = engine.matrix.determinant(big)
    assert not r.success
    assert "exceed" in (r.error or "").lower() or "limit" in (r.error or "").lower()