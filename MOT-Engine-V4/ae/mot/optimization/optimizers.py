"""Constrained and unconstrained numerical optimization."""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

import numpy as np
from scipy import optimize as scipy_optimize

from ae.mot.core.errors import ExpressionError
from ae.mot.core.safety import SafeEvaluator
from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)
from ae.mot.symbolic.algebra import _finish_meta
import sympy as sp


class OptimizationEngine:
    """Numerical optimization using SciPy."""

    def __init__(self, evaluator: SafeEvaluator | None = None) -> None:
        self.evaluator = evaluator or SafeEvaluator()

    def minimize(
        self,
        objective: str,
        variables: Sequence[str],
        x0: Sequence[float],
        *,
        method: str = "BFGS",
        bounds: Optional[Sequence[tuple[float | None, float | None]]] = None,
        constraints: Optional[list[dict[str, Any]]] = None,
        tol: float = 1e-8,
    ) -> ComputationResult:
        """
        Minimise a scalar objective function.

        Parameters
        ----------
        objective : str
            Expression in the given variables (to be minimised).
        variables : sequence of str
            Variable names appearing in the objective.
        x0 : sequence of float
            Initial guess.
        method : str
            SciPy minimize method (BFGS, L-BFGS-B, SLSQP, Nelder-Mead, …).
        bounds :
            Optional sequence of (low, high) pairs.
        constraints :
            Optional list of constraint dicts in SciPy format. For simple
            equality / inequality constraints expressed as strings, use
            the helper ``make_constraint``.
        """
        meta = new_metadata(
            domain="optimization",
            operation="minimize",
            method=f"scipy.optimize.minimize/{method}",
            inputs={
                "objective": objective,
                "variables": list(variables),
                "x0": list(x0),
                "method": method,
                "bounds": bounds,
            },
            precision=str(tol),
            is_exact=False,
        )
        with Timer() as t:
            try:
                if len(variables) != len(x0):
                    raise ValueError("Length of variables and x0 must match")
                expr = self.evaluator.parse(objective)
                syms = [sp.Symbol(v) for v in variables]
                f = sp.lambdify(syms, expr, modules=["numpy"])

                def fun(x: np.ndarray) -> float:
                    return float(f(*x))

                opts: dict[str, Any] = {"method": method, "tol": tol}
                if bounds is not None:
                    opts["bounds"] = bounds
                if constraints is not None:
                    opts["constraints"] = constraints

                res = scipy_optimize.minimize(fun, x0=np.asarray(x0, dtype=float), **opts)

                opt_success = bool(res.success)
                value = {
                    "x": res.x.tolist(),
                    "fun": float(res.fun),
                    "success": opt_success,
                    "message": str(res.message),
                    "nit": int(getattr(res, "nit", -1)),
                }
                display = (
                    f"x={value['x']}, f(x)={value['fun']:.8g}, "
                    f"success={value['success']}"
                )
                kind = ResultKind.NUMERICAL
                # Computation itself succeeded (no exception); optimizer status is in value["success"]
                # Surface non-convergence as success=False at the ComputationResult level too
                success = opt_success
                error = None if opt_success else str(res.message)
                secondary = {"raw_message": str(res.message), "optimizer_success": opt_success}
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

    def make_constraint(
        self,
        expression: str,
        variables: Sequence[str],
        *,
        kind: str = "eq",
    ) -> dict[str, Any]:
        """
        Build a SciPy-style constraint dictionary from a string expression.

        Parameters
        ----------
        expression : str
            Constraint expression (should be zero for equality, non-negative
            for inequality).
        kind : str
            ``"eq"`` or ``"ineq"``.
        """
        expr = self.evaluator.parse(expression)
        syms = [sp.Symbol(v) for v in variables]
        f = sp.lambdify(syms, expr, modules=["numpy"])

        def fun(x: np.ndarray) -> float:
            return float(f(*x))

        return {"type": kind, "fun": fun}

    def least_squares(
        self,
        residuals: Sequence[str],
        variables: Sequence[str],
        x0: Sequence[float],
        *,
        bounds: Optional[tuple[Sequence[float], Sequence[float]]] = None,
    ) -> ComputationResult:
        """
        Nonlinear least-squares.

        Parameters
        ----------
        residuals : sequence of str
            Residual expressions (the objective is ½ Σ rᵢ²).
        """
        meta = new_metadata(
            domain="optimization",
            operation="least_squares",
            method="scipy.optimize.least_squares",
            inputs={
                "residuals": list(residuals),
                "variables": list(variables),
                "x0": list(x0),
            },
            is_exact=False,
        )
        with Timer() as t:
            try:
                syms = [sp.Symbol(v) for v in variables]
                res_funcs = []
                for r in residuals:
                    expr = self.evaluator.parse(r)
                    res_funcs.append(sp.lambdify(syms, expr, modules=["numpy"]))

                def fun(x: np.ndarray) -> np.ndarray:
                    return np.array([float(f(*x)) for f in res_funcs])

                kwargs: dict[str, Any] = {}
                if bounds is not None:
                    kwargs["bounds"] = bounds

                res = scipy_optimize.least_squares(
                    fun, x0=np.asarray(x0, dtype=float), **kwargs
                )
                opt_success = bool(res.success)
                value = {
                    "x": res.x.tolist(),
                    "cost": float(res.cost),
                    "success": opt_success,
                    "nfev": int(res.nfev),
                    "message": str(getattr(res, "message", "")),
                }
                display = (
                    f"x={value['x']}, cost={value['cost']:.8g}, "
                    f"success={opt_success}"
                )
                kind = ResultKind.NUMERICAL
                success = opt_success
                error = None if opt_success else str(getattr(res, "message", "least_squares did not converge"))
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