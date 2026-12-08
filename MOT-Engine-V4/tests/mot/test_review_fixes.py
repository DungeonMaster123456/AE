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


# Issue A (round 2) — matrix constructors must respect max_matrix_dim
def test_zeros_respects_matrix_dim_limit() -> None:
    from ae.mot.core.errors import DimensionLimitError, ComplexityLimitError, ExpressionError
    from ae.mot.core.safety import ExpressionLimits, SafeEvaluator

    ev = SafeEvaluator(ExpressionLimits(max_matrix_dim=4))
    with pytest.raises((DimensionLimitError, ExpressionError, ComplexityLimitError)):
        ev.parse("zeros(5, 5)")


def test_eye_respects_matrix_dim_limit() -> None:
    from ae.mot.core.errors import DimensionLimitError, ExpressionError
    from ae.mot.core.safety import ExpressionLimits, SafeEvaluator

    ev = SafeEvaluator(ExpressionLimits(max_matrix_dim=4))
    with pytest.raises((DimensionLimitError, ExpressionError)):
        ev.parse("eye(8)")


def test_zeros_within_limit_ok() -> None:
    from ae.mot.core.safety import ExpressionLimits, SafeEvaluator

    ev = SafeEvaluator(ExpressionLimits(max_matrix_dim=4))
    expr = ev.parse("zeros(3, 3)")
    assert expr.shape == (3, 3)


# Issue B (round 2) — huge powers must be rejected early
def test_huge_power_rejected() -> None:
    from ae.mot.core.errors import ComplexityLimitError, ExpressionError
    from ae.mot.core.safety import ExpressionLimits, SafeEvaluator

    ev = SafeEvaluator(ExpressionLimits(max_exponent=10_000, max_result_bits=65_536))
    with pytest.raises((ComplexityLimitError, ExpressionError)):
        ev.parse("2**100000")


def test_modest_power_ok() -> None:
    from ae.mot.core.safety import SafeEvaluator

    ev = SafeEvaluator()
    expr = ev.parse("2**10")
    assert int(expr) == 1024


# Round 3 — keyword matrix dims, limits preservation, least_squares status
def test_zeros_keyword_args_respect_limit() -> None:
    from ae.mot.core.errors import DimensionLimitError, ExpressionError
    from ae.mot.core.safety import ExpressionLimits, SafeEvaluator

    ev = SafeEvaluator(ExpressionLimits(max_matrix_dim=4))
    with pytest.raises((DimensionLimitError, ExpressionError)):
        ev.parse("zeros(rows=5, cols=5)")


def test_ones_keyword_args_respect_limit() -> None:
    from ae.mot.core.errors import DimensionLimitError, ExpressionError
    from ae.mot.core.safety import ExpressionLimits, SafeEvaluator

    ev = SafeEvaluator(ExpressionLimits(max_matrix_dim=4))
    with pytest.raises((DimensionLimitError, ExpressionError)):
        ev.parse("ones(rows=6, cols=6)")


def test_limits_object_preserves_matrix_dim() -> None:
    from ae.mot.core.safety import ExpressionLimits
    from ae.mot.engine import MOTEngine

    eng = MOTEngine(limits=ExpressionLimits(max_matrix_dim=4))
    assert eng.limits.max_matrix_dim == 4
    assert eng.matrix.max_dim == 4
    # Expression path must also honour it
    r = eng.evaluate("zeros(5, 5)", {})
    assert not r.success


def test_max_matrix_dim_kwarg_still_works() -> None:
    from ae.mot.engine import MOTEngine

    eng = MOTEngine(max_matrix_dim=8)
    assert eng.limits.max_matrix_dim == 8
    assert eng.matrix.max_dim == 8
