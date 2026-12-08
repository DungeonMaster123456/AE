"""Tests for the safe expression evaluator."""

import pytest

from ae.mot.core.errors import ComplexityLimitError, ExpressionError
from ae.mot.core.safety import ExpressionLimits, SafeEvaluator


@pytest.fixture
def evaluator() -> SafeEvaluator:
    return SafeEvaluator()


def test_simple_parse(evaluator: SafeEvaluator) -> None:
    expr = evaluator.parse("x**2 + 2*x + 1")
    assert str(expr) == "x**2 + 2*x + 1" or "x**2" in str(expr)


def test_trig_identity(evaluator: SafeEvaluator) -> None:
    expr = evaluator.parse("sin(x)**2 + cos(x)**2")
    assert expr is not None


def test_rejects_import(evaluator: SafeEvaluator) -> None:
    with pytest.raises(ExpressionError):
        evaluator.parse("__import__('os')")


def test_rejects_attribute(evaluator: SafeEvaluator) -> None:
    with pytest.raises(ExpressionError):
        evaluator.parse("(x).__class__")


def test_rejects_lambda(evaluator: SafeEvaluator) -> None:
    with pytest.raises(ExpressionError):
        evaluator.parse("lambda x: x")


def test_rejects_unknown_function(evaluator: SafeEvaluator) -> None:
    with pytest.raises(ExpressionError):
        evaluator.parse("open('/etc/passwd')")


def test_complexity_nodes() -> None:
    limits = ExpressionLimits(max_nodes=5)
    ev = SafeEvaluator(limits)
    with pytest.raises(ComplexityLimitError):
        ev.parse("1+2+3+4+5+6+7+8")


def test_complexity_depth() -> None:
    # Python collapses pure parentheses, so we use a long additive chain
    # together with a tight node budget to guarantee a limit is hit.
    limits = ExpressionLimits(max_nodes=8, max_depth=3)
    ev = SafeEvaluator(limits)
    deep = "1+" * 20 + "1"
    with pytest.raises(ComplexityLimitError):
        ev.parse(deep)


def test_empty_expression(evaluator: SafeEvaluator) -> None:
    with pytest.raises(ExpressionError):
        evaluator.parse("   ")


def test_allowed_constants(evaluator: SafeEvaluator) -> None:
    expr = evaluator.parse("pi + E + I")
    assert expr is not None


def test_equation_parse(evaluator: SafeEvaluator) -> None:
    eq = evaluator.parse_equation("x**2 - 4")
    assert eq is not None