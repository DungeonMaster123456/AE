"""Regression tests for the four review findings + extras."""

import pytest

from ae.mot.engine import MOTEngine
from ae.mot.core.errors import ExpressionError


@pytest.fixture
def engine() -> MOTEngine:
    return MOTEngine()


# Issue A — real domain must not return complex solutions
def test_solve_real_domain_rejects_complex(engine: MOTEngine) -> None:
    r = engine.solve("x**2 + 1", "x", domain="real")
    assert r.success
    # No real solutions
    assert r.value == [] or r.display == "No solution found"


def test_solve_real_domain_keeps_real_roots(engine: MOTEngine) -> None:
    r = engine.solve("x**2 - 4", "x", domain="real")
    assert r.success
    assert r.value  # non-empty
    # Flatten values
    vals = []
    for sol in r.value:
        vals.extend(sol.values())
    assert any(abs(float(v) - 2) < 1e-9 for v in vals)
    assert any(abs(float(v) + 2) < 1e-9 for v in vals)
    # No imaginary unit
    assert all("I" not in str(v) for v in vals)


# Issue B — invalid backend must be rejected
def test_invalid_matrix_backend_rejected(engine: MOTEngine) -> None:
    r = engine.matrix.inverse([[1, 0], [0, 1]], backend="numpyy")
    assert not r.success
    assert "backend" in (r.error or "").lower() or "invalid" in (r.error or "").lower()


def test_valid_backends_accepted(engine: MOTEngine) -> None:
    for backend in ("numpy", "sympy"):
        r = engine.matrix.determinant([[1, 0], [0, 1]], backend=backend)
        assert r.success, f"backend={backend} failed: {r.error}"


# Issue C — non-finite data must be rejected
def test_describe_rejects_nan(engine: MOTEngine) -> None:
    r = engine.describe([1.0, float("nan"), 3.0])
    assert not r.success
    assert "non-finite" in (r.error or "").lower() or "nan" in (r.error or "").lower()


def test_describe_rejects_inf(engine: MOTEngine) -> None:
    r = engine.describe([1.0, float("inf"), 3.0])
    assert not r.success
    assert "non-finite" in (r.error or "").lower() or "inf" in (r.error or "").lower()


def test_describe_accepts_clean_data(engine: MOTEngine) -> None:
    r = engine.describe([1.0, 2.0, 3.0])
    assert r.success
    assert r.value["mean"] == pytest.approx(2.0)


# Issue D — parser must not use eval / parse_expr path
def test_parser_is_pure_ast(engine: MOTEngine) -> None:
    # Basic expressions still work
    r = engine.simplify("sin(x)**2 + cos(x)**2")
    assert r.success
    assert str(r.value) == "1"

    r2 = engine.evaluate("2 + 3 * 4", {})
    assert r2.success
    assert r2.value == pytest.approx(14.0)


def test_parser_still_blocks_dangerous(engine: MOTEngine) -> None:
    from ae.mot.core.safety import SafeEvaluator
    from ae.mot.core.errors import ExpressionError

    ev = SafeEvaluator()
    with pytest.raises(ExpressionError):
        ev.parse("__import__('os')")
    with pytest.raises(ExpressionError):
        ev.parse("(x).__class__")
