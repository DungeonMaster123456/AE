"""Symbolic algebra: simplification, expansion, factoring, substitution."""

from __future__ import annotations

from typing import Any, Optional

import sympy as sp

from ae.mot.core.errors import ExpressionError, UnsupportedOperationError
from ae.mot.core.safety import SafeEvaluator
from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)


class AlgebraEngine:
    """Symbolic algebraic manipulation."""

    def __init__(self, evaluator: SafeEvaluator | None = None) -> None:
        self.evaluator = evaluator or SafeEvaluator()

    def simplify(
        self,
        expression: str,
        *,
        symbols: Optional[dict[str, Any]] = None,
        ratio: float = 1.7,
    ) -> ComputationResult:
        """
        Simplify a symbolic expression.

        Parameters
        ----------
        expression : str
            Expression to simplify.
        symbols : dict, optional
            Pre-defined symbol map.
        ratio : float
            SymPy simplify ratio parameter.
        """
        meta = new_metadata(
            domain="symbolic",
            operation="simplify",
            method="sympy.simplify",
            inputs={"expression": expression, "ratio": ratio},
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                simplified = sp.simplify(expr, ratio=ratio)
                display = str(simplified)
                latex = sp.latex(simplified)
                kind = ResultKind.EXACT
                success = True
                error = None
                value = simplified
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success,
            value=value,
            kind=kind,
            display=display,
            latex=latex,
            metadata=meta,
            error=error,
        )

    def expand(self, expression: str, *, symbols: Optional[dict[str, Any]] = None) -> ComputationResult:
        """Expand a symbolic expression."""
        meta = new_metadata(
            domain="symbolic",
            operation="expand",
            method="sympy.expand",
            inputs={"expression": expression},
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                expanded = sp.expand(expr)
                value = expanded
                display = str(expanded)
                latex = sp.latex(expanded)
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

    def factor(self, expression: str, *, symbols: Optional[dict[str, Any]] = None) -> ComputationResult:
        """Factor a polynomial expression."""
        meta = new_metadata(
            domain="symbolic",
            operation="factor",
            method="sympy.factor",
            inputs={"expression": expression},
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                factored = sp.factor(expr)
                value = factored
                display = str(factored)
                latex = sp.latex(factored)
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

    def collect(
        self,
        expression: str,
        sym: str,
        *,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """Collect terms involving a symbol."""
        meta = new_metadata(
            domain="symbolic",
            operation="collect",
            method="sympy.collect",
            inputs={"expression": expression, "symbol": sym},
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                s = sp.Symbol(sym)
                collected = sp.collect(expr, s)
                value = collected
                display = str(collected)
                latex = sp.latex(collected)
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

    def substitute(
        self,
        expression: str,
        replacements: dict[str, str | float | int],
        *,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """
        Perform substitution on an expression.

        Parameters
        ----------
        expression : str
            Source expression.
        replacements : dict
            Mapping of symbol name -> value (string expression or number).
        """
        meta = new_metadata(
            domain="symbolic",
            operation="substitute",
            method="sympy.subs",
            inputs={"expression": expression, "replacements": replacements},
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                subs_dict = {}
                for k, v in replacements.items():
                    key = sp.Symbol(k)
                    if isinstance(v, str):
                        subs_dict[key] = self.evaluator.parse(v, symbols=_to_symbols(symbols))
                    else:
                        subs_dict[key] = v
                result = expr.subs(subs_dict)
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

    def partial_fraction(
        self,
        expression: str,
        variable: str,
        *,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """Compute the partial fraction decomposition of a rational expression."""
        meta = new_metadata(
            domain="symbolic",
            operation="partial_fraction",
            method="sympy.apart",
            inputs={"expression": expression, "variable": variable},
            is_exact=True,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression, symbols=_to_symbols(symbols))
                var = sp.Symbol(variable)
                result = sp.apart(expr, var)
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


def _to_symbols(symbols: Optional[dict[str, Any]]) -> Optional[dict[str, sp.Symbol]]:
    if symbols is None:
        return None
    out: dict[str, sp.Symbol] = {}
    for k, v in symbols.items():
        if isinstance(v, sp.Symbol):
            out[k] = v
        else:
            out[k] = sp.Symbol(str(k))
    return out


def _finish_meta(meta, elapsed_ms: float, success: bool):
    from dataclasses import replace
    return replace(
        meta,
        execution_time_ms=elapsed_ms,
        verified=False,
    )