"""Symbolic differentiation and integration."""

from __future__ import annotations

from typing import Any, Optional

import sympy as sp

from ae.mot.core.safety import SafeEvaluator
from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)
from ae.mot.symbolic.algebra import _finish_meta, _to_symbols


class CalculusEngine:
    """Symbolic calculus operations."""

    def __init__(self, evaluator: SafeEvaluator | None = None) -> None:
        self.evaluator = evaluator or SafeEvaluator()

    def differentiate(
        self,
        expression: str,
        variable: str,
        *,
        order: int = 1,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """
        Compute the symbolic derivative of an expression.

        Parameters
        ----------
        expression : str
            Expression to differentiate.
        variable : str
            Differentiation variable.
        order : int
            Order of the derivative (default 1).
        """
        if order < 1 or order > 20:
            return ComputationResult(
                success=False,
                value=None,
                kind=ResultKind.ERROR,
                display="",
                metadata=new_metadata(
                    domain="symbolic",
                    operation="differentiate",
                    method="sympy.diff",
                    inputs={"expression": expression, "variable": variable, "order": order},
                ),
                error="Derivative order must be between 1 and 20",
            )

        meta = new_metadata(
            domain="symbolic",
            operation="differentiate",
            method="sympy.diff",
            inputs={"expression": expression, "variable": variable, "order": order},
            is_exact=True,
            assumptions=[f"differentiating with respect to {variable}"],
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                var = sp.Symbol(variable)
                result = sp.diff(expr, var, order)
                value = result
                display = str(result)
                latex = sp.latex(result)
                kind = ResultKind.EXACT
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def integrate(
        self,
        expression: str,
        variable: str,
        *,
        definite: bool = False,
        lower: Optional[str | float] = None,
        upper: Optional[str | float] = None,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """
        Compute a symbolic integral (indefinite or definite).

        Parameters
        ----------
        expression : str
            Integrand.
        variable : str
            Integration variable.
        definite : bool
            If True, compute a definite integral.
        lower, upper :
            Limits for a definite integral (numbers or expression strings).
        """
        meta = new_metadata(
            domain="symbolic",
            operation="integrate",
            method="sympy.integrate",
            inputs={
                "expression": expression,
                "variable": variable,
                "definite": definite,
                "lower": lower,
                "upper": upper,
            },
            is_exact=True,
            assumptions=[f"integrating with respect to {variable}"],
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                var = sp.Symbol(variable)
                if definite:
                    if lower is None or upper is None:
                        raise ValueError("Definite integral requires lower and upper limits")
                    lo = self._parse_limit(lower, symbols)
                    up = self._parse_limit(upper, symbols)
                    result = sp.integrate(expr, (var, lo, up))
                else:
                    result = sp.integrate(expr, var)
                # Classify exactness: some integrals return unevaluated Integral
                is_exact = not isinstance(result, sp.Integral)
                value = result
                display = str(result)
                latex = sp.latex(result)
                kind = ResultKind.EXACT if is_exact else ResultKind.SYMBOLIC
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
                is_exact = False
        meta = _finish_meta(meta, t.elapsed_ms, success)
        from dataclasses import replace
        meta = replace(meta, is_exact=is_exact)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def limit(
        self,
        expression: str,
        variable: str,
        point: str | float,
        *,
        direction: str = "+",
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """
        Compute a symbolic limit.

        Parameters
        ----------
        direction : str
            '+' (right), '-' (left) or '+-' (both / two-sided).
        """
        meta = new_metadata(
            domain="symbolic",
            operation="limit",
            method="sympy.limit",
            inputs={
                "expression": expression,
                "variable": variable,
                "point": point,
                "direction": direction,
            },
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                var = sp.Symbol(variable)
                pt = self._parse_limit(point, symbols)
                dir_map = {"+": "+", "-": "-", "+-": "+-"}
                d = dir_map.get(direction, "+")
                result = sp.limit(expr, var, pt, dir=d)
                value = result
                display = str(result)
                latex = sp.latex(result)
                kind = ResultKind.EXACT
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def series(
        self,
        expression: str,
        variable: str,
        point: str | float = 0,
        *,
        order: int = 6,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """Compute a Taylor / Laurent series expansion."""
        if order < 1 or order > 30:
            return ComputationResult(
                success=False,
                value=None,
                kind=ResultKind.ERROR,
                display="",
                metadata=new_metadata(
                    domain="symbolic",
                    operation="series",
                    method="sympy.series",
                    inputs={"expression": expression, "order": order},
                ),
                error="Series order must be between 1 and 30",
            )
        meta = new_metadata(
            domain="symbolic",
            operation="series",
            method="sympy.series",
            inputs={
                "expression": expression,
                "variable": variable,
                "point": point,
                "order": order,
            },
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                var = sp.Symbol(variable)
                pt = self._parse_limit(point, symbols)
                result = expr.series(var, pt, order)
                value = result
                display = str(result)
                latex = sp.latex(result)
                kind = ResultKind.EXACT
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def _parse_limit(self, value: str | float | int, symbols: Optional[dict[str, Any]]) -> Any:
        if isinstance(value, (int, float)):
            return value
        return self.evaluator.parse(str(value), symbols=_to_symbols(symbols))