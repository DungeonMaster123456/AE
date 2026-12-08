"""Independent verification of mathematical results."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import sympy as sp

from ae.mot.core.safety import SafeEvaluator
from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)
from ae.mot.symbolic.algebra import _finish_meta, _to_symbols


class VerificationEngine:
    """
    Independent checks: residual evaluation, exact-vs-approximate classification,
    and cross-backend consistency.
    """

    def __init__(self, evaluator: SafeEvaluator | None = None) -> None:
        self.evaluator = evaluator or SafeEvaluator()

    def residual(
        self,
        expression: str,
        substitutions: dict[str, float | int | str],
        *,
        expected: float = 0.0,
        tol: float = 1e-8,
    ) -> ComputationResult:
        """
        Evaluate an expression (typically a residual) after substitution and
        compare against an expected value.

        Useful for verifying that a candidate solution satisfies an equation.
        """
        meta = new_metadata(
            domain="verification",
            operation="residual",
            method="subs + numerical eval",
            inputs={
                "expression": expression,
                "substitutions": substitutions,
                "expected": expected,
                "tol": tol,
            },
            precision=str(tol),
            is_exact=False,
        )
        with Timer() as t:
            try:
                expr = self.evaluator.parse(expression)
                subs = {}
                for k, v in substitutions.items():
                    if isinstance(v, str):
                        subs[sp.Symbol(k)] = self.evaluator.parse(v)
                    else:
                        subs[sp.Symbol(k)] = v
                residual_val = float(sp.N(expr.subs(subs)))
                abs_err = abs(residual_val - expected)
                passed = abs_err <= tol
                value = {
                    "residual": residual_val,
                    "expected": expected,
                    "abs_error": abs_err,
                    "passed": passed,
                    "tol": tol,
                }
                display = (
                    f"residual={residual_val:.6g}, |err|={abs_err:.3e}, "
                    f"passed={passed}"
                )
                kind = ResultKind.VERIFIED if passed else ResultKind.UNVERIFIED
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        from dataclasses import replace
        if success and value is not None:
            meta = replace(
                meta,
                verified=value["passed"],
                residual=value["residual"],
            )
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            metadata=meta, error=error,
        )

    def classify_exactness(
        self,
        value: Any,
    ) -> ComputationResult:
        """
        Heuristically classify whether a result is exact (symbolic / integer /
        rational) or approximate / numerical.
        """
        meta = new_metadata(
            domain="verification",
            operation="classify_exactness",
            method="type inspection",
            inputs={"type": type(value).__name__},
        )
        with Timer() as t:
            try:
                is_exact = False
                reason = "unknown"
                if isinstance(value, (int, sp.Integer)):
                    is_exact = True
                    reason = "integer"
                elif isinstance(value, sp.Rational):
                    is_exact = True
                    reason = "rational"
                elif isinstance(value, sp.Basic):
                    if value.is_exact is True:
                        is_exact = True
                        reason = "sympy exact"
                    elif value.free_symbols:
                        is_exact = True
                        reason = "symbolic expression"
                    else:
                        # numeric sympy object
                        is_exact = False
                        reason = "sympy numerical"
                elif isinstance(value, float):
                    is_exact = False
                    reason = "python float"
                elif isinstance(value, (list, tuple, dict)):
                    is_exact = False
                    reason = "container (assumed numerical)"
                else:
                    is_exact = False
                    reason = f"type {type(value).__name__}"

                value_out = {"is_exact": is_exact, "reason": reason}
                display = f"exact={is_exact} ({reason})"
                kind = ResultKind.EXACT if is_exact else ResultKind.APPROXIMATE
                success = True
                error = None
            except Exception as exc:
                success = False
                value_out = None
                display = ""
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        from dataclasses import replace
        meta = replace(meta, is_exact=is_exact if success else False)
        return ComputationResult(
            success=success, value=value_out, kind=kind, display=display,
            metadata=meta, error=error,
        )

    def cross_check_matrix_inverse(
        self,
        matrix: Sequence[Sequence[float | int]],
        inverse: Sequence[Sequence[float | int]],
        *,
        tol: float = 1e-8,
    ) -> ComputationResult:
        """
        Verify that A @ A_inv ≈ I by computing the residual norm.
        """
        meta = new_metadata(
            domain="verification",
            operation="cross_check_matrix_inverse",
            method="numpy residual norm",
            inputs={"shape": (len(matrix), len(matrix[0]) if matrix else 0), "tol": tol},
            precision=str(tol),
            is_exact=False,
        )
        with Timer() as t:
            try:
                A = np.asarray(matrix, dtype=float)
                Ainv = np.asarray(inverse, dtype=float)
                product = A @ Ainv
                identity = np.eye(A.shape[0])
                residual_norm = float(np.linalg.norm(product - identity, ord="fro"))
                passed = residual_norm <= tol
                value = {
                    "residual_frobenius_norm": residual_norm,
                    "passed": passed,
                    "tol": tol,
                }
                display = f"||A A⁻¹ - I||_F = {residual_norm:.3e}, passed={passed}"
                kind = ResultKind.VERIFIED if passed else ResultKind.UNVERIFIED
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        from dataclasses import replace
        if success and value is not None:
            meta = replace(meta, verified=value["passed"], residual=value["residual_frobenius_norm"])
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            metadata=meta, error=error,
        )