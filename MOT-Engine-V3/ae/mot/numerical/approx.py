"""Numerical evaluation, root finding and approximation utilities."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
import sympy as sp
from scipy import optimize as scipy_optimize

from ae.mot.core.errors import ExpressionError, NumericalInstabilityError
from ae.mot.core.safety import SafeEvaluator
from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)
from ae.mot.symbolic.algebra import _finish_meta, _to_symbols


class NumericalEngine:
    """Numerical evaluation and approximation."""

    def __init__(self, evaluator: SafeEvaluator | None = None) -> None:
        self.evaluator = evaluator or SafeEvaluator()

    def evaluate(
        self,
        expression: str,
        substitutions: dict[str, float],
        *,
        precision: int = 15,
    ) -> ComputationResult:
        """
        Numerically evaluate an expression after substituting numeric values.

        Parameters
        ----------
        expression : str
            Symbolic expression.
        substitutions : dict
            Mapping variable name → float value.
        precision : int
            Decimal digits of precision for the result.
        """
        meta = new_metadata(
            domain="numerical",
            operation="evaluate",
            method="sympy.N / lambdify",
            inputs={"expression": expression, "substitutions": substitutions},
            precision=f"{precision} digits",
            is_exact=False,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression)
                subs = {sp.Symbol(k): v for k, v in substitutions.items()}
                numeric = expr.subs(subs)
                result = sp.N(numeric, precision)
                # Prefer a Python float when possible
                try:
                    value = float(result)
                except (TypeError, ValueError):
                    value = complex(result) if result.is_complex else result
                display = str(value)
                kind = ResultKind.NUMERICAL
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            metadata=meta, error=error,
        )

    def root(
        self,
        expression: str,
        variable: str,
        bracket: tuple[float, float] | None = None,
        x0: float | None = None,
        *,
        method: str = "brentq",
        tol: float = 1.48e-8,
    ) -> ComputationResult:
        """
        Find a real root of an expression using SciPy.

        Provide either a bracket (for brentq / bisect) or an initial guess x0
        (for newton / secant-style methods).
        """
        meta = new_metadata(
            domain="numerical",
            operation="root",
            method=f"scipy.optimize.{method}",
            inputs={
                "expression": expression,
                "variable": variable,
                "bracket": bracket,
                "x0": x0,
                "tol": tol,
            },
            precision=str(tol),
            is_exact=False,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression)
                var = sp.Symbol(variable)
                f = sp.lambdify(var, expr, modules=["numpy"])

                if method in ("brentq", "bisect", "ridder") and bracket is not None:
                    root = scipy_optimize.root_scalar(
                        f, bracket=bracket, method=method, xtol=tol
                    )
                elif x0 is not None:
                    root = scipy_optimize.root_scalar(
                        f, x0=x0, method=method if method != "brentq" else "secant", xtol=tol
                    )
                else:
                    raise ValueError("Either bracket or x0 must be supplied")

                if not root.converged:
                    raise NumericalInstabilityError(
                        f"Root finder did not converge: {root.flag}"
                    )
                value = float(root.root)
                display = f"{value}"
                kind = ResultKind.NUMERICAL
                success = True
                error = None
                secondary = {
                    "iterations": getattr(root, "iterations", None),
                    "function_calls": getattr(root, "function_calls", None),
                    "converged": root.converged,
                }
            except Exception as exc:
                success = False
                value = None
                display = ""
                kind = ResultKind.ERROR
                error = str(exc)
                secondary = None
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            metadata=meta, error=error, secondary=secondary,
        )

    def numerical_integral(
        self,
        expression: str,
        variable: str,
        lower: float,
        upper: float,
        *,
        epsabs: float = 1.49e-8,
    ) -> ComputationResult:
        """Numerically integrate an expression over a finite interval (SciPy quad)."""
        from scipy import integrate as scipy_integrate

        meta = new_metadata(
            domain="numerical",
            operation="numerical_integral",
            method="scipy.integrate.quad",
            inputs={
                "expression": expression,
                "variable": variable,
                "lower": lower,
                "upper": upper,
            },
            precision=str(epsabs),
            is_exact=False,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression)
                var = sp.Symbol(variable)
                f = sp.lambdify(var, expr, modules=["numpy"])
                result, abserr = scipy_integrate.quad(f, lower, upper, epsabs=epsabs)
                value = float(result)
                display = f"{value} ± {abserr}"
                kind = ResultKind.NUMERICAL
                success = True
                error = None
                secondary = {"abs_error": abserr}
            except Exception as exc:
                success = False
                value = None
                display = ""
                kind = ResultKind.ERROR
                error = str(exc)
                secondary = None
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            metadata=meta, error=error, secondary=secondary,
        )

    def approximate(
        self,
        expression: str,
        *,
        n_digits: int = 15,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """Return a high-precision numerical approximation of a constant expression."""
        meta = new_metadata(
            domain="numerical",
            operation="approximate",
            method="sympy.N",
            inputs={"expression": expression, "n_digits": n_digits},
            precision=f"{n_digits} digits",
            is_exact=False,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                result = sp.N(expr, n_digits)
                try:
                    value = float(result)
                except (TypeError, ValueError):
                    value = result
                display = str(result)
                kind = ResultKind.APPROXIMATE
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            metadata=meta, error=error,
        )