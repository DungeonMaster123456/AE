"""Symbolic equation and system solving."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import sympy as sp

from ae.mot.core.safety import SafeEvaluator
from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)
from ae.mot.symbolic.algebra import _finish_meta, _to_symbols


def _is_real_expr(expr: Any) -> bool:
    """Return True if *expr* is free of imaginary units / complex values."""
    try:
        if expr.has(sp.I):
            return False
        # Numerical check when possible
        if expr.is_real is False:
            return False
        if expr.is_real is True:
            return True
        # Conservative: try numerical evaluation
        num = expr.evalf()
        if getattr(num, "is_Number", False) and num.is_real is False:
            return False
        return True
    except Exception:
        return False


class SolverEngine:
    """Solve equations and systems symbolically."""

    def __init__(self, evaluator: SafeEvaluator | None = None) -> None:
        self.evaluator = evaluator or SafeEvaluator()

    def solve(
        self,
        equations: str | Sequence[str],
        variables: str | Sequence[str],
        *,
        domain: str = "complex",
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """
        Solve equation(s) for the given variable(s).

        Parameters
        ----------
        equations :
            Single equation string or sequence of equation strings.
            Equations may use ``=`` or be implicit (expression = 0).
        variables :
            Variable name or sequence of variable names.
        domain : str
            ``"complex"`` (default) or ``"real"``.
        """
        eq_list = [equations] if isinstance(equations, str) else list(equations)
        var_list = [variables] if isinstance(variables, str) else list(variables)

        meta = new_metadata(
            domain="symbolic",
            operation="solve",
            method="sympy.solve",
            inputs={"equations": eq_list, "variables": var_list, "domain": domain},
            is_exact=True,
            assumptions=[f"domain={domain}"],
        )
        with Timer() as t:
            try:
                syms = _to_symbols(symbols) or {}
                for v in var_list:
                    if v not in syms:
                        syms[v] = sp.Symbol(v)

                parsed_eqs = []
                for eq_str in eq_list:
                    parsed = self.evaluator.parse_equation(eq_str, symbols=syms)
                    if isinstance(parsed, sp.Equality):
                        parsed_eqs.append(parsed)
                    elif isinstance(parsed, sp.Rel):
                        parsed_eqs.append(parsed)
                    else:
                        # Treat as expression = 0
                        parsed_eqs.append(sp.Eq(parsed, 0))

                vars_sym = [syms[v] for v in var_list]
                domain_norm = (domain or "complex").lower().strip()
                if domain_norm not in ("complex", "real"):
                    raise ValueError("domain must be 'complex' or 'real'")

                if len(parsed_eqs) == 1 and len(vars_sym) == 1:
                    if domain_norm == "real":
                        # Use solveset with Reals for correct real-domain filtering
                        solset = sp.solveset(parsed_eqs[0], vars_sym[0], domain=sp.Reals)
                        if solset is sp.EmptySet or solset == sp.EmptySet:
                            solutions = []
                        elif isinstance(solset, sp.FiniteSet):
                            solutions = [{vars_sym[0]: s} for s in solset]
                        else:
                            # Interval / ImageSet / etc. — surface as symbolic description
                            solutions = [{vars_sym[0]: solset}]
                    else:
                        solutions = sp.solve(parsed_eqs[0], vars_sym[0], dict=True)
                else:
                    solutions = sp.solve(parsed_eqs, vars_sym, dict=True)
                    if domain_norm == "real" and solutions:
                        # Filter out solutions that are not real
                        filtered = []
                        for sol in solutions:
                            if all(_is_real_expr(v) for v in sol.values()):
                                filtered.append(sol)
                        solutions = filtered

                # Normalise output
                if not solutions:
                    display = "No solution found"
                    value: Any = []
                else:
                    value = solutions
                    display = "; ".join(
                        ", ".join(f"{k} = {v}" for k, v in sol.items()) for sol in solutions
                    )

                latex = None
                try:
                    latex = sp.latex(solutions)
                except Exception:
                    pass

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
            success=success,
            value=value,
            kind=kind,
            display=display,
            latex=latex,
            metadata=meta,
            error=error,
            secondary={"n_solutions": len(value) if isinstance(value, list) else 0},
        )

    def nsolve(
        self,
        equations: str | Sequence[str],
        variables: str | Sequence[str],
        guess: Sequence[float],
        *,
        symbols: Optional[dict[str, Any]] = None,
        prec: int = 15,
    ) -> ComputationResult:
        """
        Numerically solve equation(s) starting from an initial guess.

        This is a hybrid symbolic→numerical path using SymPy's nsolve.
        """
        eq_list = [equations] if isinstance(equations, str) else list(equations)
        var_list = [variables] if isinstance(variables, str) else list(variables)

        meta = new_metadata(
            domain="symbolic",
            operation="nsolve",
            method="sympy.nsolve",
            inputs={
                "equations": eq_list,
                "variables": var_list,
                "guess": list(guess),
                "prec": prec,
            },
            precision=f"{prec} digits",
            is_exact=False,
        )
        with Timer() as t:
            try:
                syms = _to_symbols(symbols) or {}
                for v in var_list:
                    if v not in syms:
                        syms[v] = sp.Symbol(v)

                parsed_eqs = []
                for eq_str in eq_list:
                    parsed = self.evaluator.parse_equation(eq_str, symbols=syms)
                    if isinstance(parsed, sp.Equality):
                        parsed_eqs.append(parsed.lhs - parsed.rhs)
                    else:
                        parsed_eqs.append(parsed)

                vars_sym = [syms[v] for v in var_list]
                if len(parsed_eqs) == 1:
                    sol = sp.nsolve(parsed_eqs[0], vars_sym[0], guess[0], prec=prec)
                    value = {str(vars_sym[0]): sol}
                else:
                    sol = sp.nsolve(parsed_eqs, vars_sym, guess, prec=prec)
                    value = {str(v): s for v, s in zip(vars_sym, sol)}

                display = ", ".join(f"{k} ≈ {v}" for k, v in value.items())
                kind = ResultKind.NUMERICAL
                success = True
                error = None
                latex = None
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

    def linsolve(
        self,
        equations: Sequence[str],
        variables: Sequence[str],
        *,
        symbols: Optional[dict[str, Any]] = None,
    ) -> ComputationResult:
        """Solve a linear system using sympy.linsolve (exact)."""
        meta = new_metadata(
            domain="symbolic",
            operation="linsolve",
            method="sympy.linsolve",
            inputs={"equations": list(equations), "variables": list(variables)},
            is_exact=True,
        )
        with Timer() as t:
            try:
                syms = _to_symbols(symbols) or {}
                for v in variables:
                    if v not in syms:
                        syms[v] = sp.Symbol(v)
                parsed = []
                for eq_str in equations:
                    p = self.evaluator.parse_equation(eq_str, symbols=syms)
                    if isinstance(p, sp.Equality):
                        parsed.append(p)
                    else:
                        parsed.append(sp.Eq(p, 0))
                vars_sym = [syms[v] for v in variables]
                result = sp.linsolve(parsed, vars_sym)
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