"""
MOTEngine — primary public façade for the Mathematical Operations Thinker.

BBB / OHAT should interact with MOT exclusively through this class (or the
module-level convenience functions).
"""

from __future__ import annotations

from typing import Any, Optional

from ae.mot.core.errors import UnsupportedOperationError
from ae.mot.core.safety import ExpressionLimits, SafeEvaluator
from ae.mot.core.types import ComputationResult, ResultKind
from ae.mot.matrix.operations import MatrixEngine
from ae.mot.numerical.approx import NumericalEngine
from ae.mot.optimization.optimizers import OptimizationEngine
from ae.mot.stats.descriptive import StatsEngine
from ae.mot.symbolic.algebra import AlgebraEngine
from ae.mot.symbolic.calculus import CalculusEngine
from ae.mot.symbolic.solver import SolverEngine
from ae.mot.verification.checks import VerificationEngine


class MOTEngine:
    """
    Unified entry point for all MOT capabilities.

    Example
    -------
    >>> engine = MOTEngine()
    >>> r = engine.simplify("sin(x)**2 + cos(x)**2")
    >>> print(r.display)          # 1
    >>> print(r.kind)             # ResultKind.EXACT
    >>> print(r.metadata.is_exact)
    True
    """

    def __init__(
        self,
        *,
        limits: ExpressionLimits | None = None,
        max_matrix_dim: int | None = None,
    ) -> None:
        """
        Parameters
        ----------
        limits :
            Full expression limits. When provided, its ``max_matrix_dim`` is used
            unless *max_matrix_dim* is also given explicitly.
        max_matrix_dim :
            Convenience override for matrix size. Defaults to 64 when neither
            this nor ``limits.max_matrix_dim`` is set.
        """
        if limits is None:
            dim = 64 if max_matrix_dim is None else max_matrix_dim
            limits = ExpressionLimits(max_matrix_dim=dim)
        elif max_matrix_dim is not None:
            from dataclasses import replace
            limits = replace(limits, max_matrix_dim=max_matrix_dim)
        # else: use limits as-is (preserves user-supplied max_matrix_dim)

        self.limits = limits
        self.evaluator = SafeEvaluator(self.limits)
        dim = self.limits.max_matrix_dim

        self.algebra = AlgebraEngine(self.evaluator)
        self.calculus = CalculusEngine(self.evaluator)
        self.solver = SolverEngine(self.evaluator)
        self.numerical = NumericalEngine(self.evaluator)
        self.matrix = MatrixEngine(max_dim=dim)
        self.stats = StatsEngine()
        self.optimization = OptimizationEngine(self.evaluator)
        self.verification = VerificationEngine(self.evaluator)

    # ------------------------------------------------------------------
    # High-level dispatch (useful for BBB integration)
    # ------------------------------------------------------------------

    def compute(
        self,
        domain: str,
        operation: str,
        params: dict[str, Any],
    ) -> ComputationResult:
        """
        Generic dispatch entry point.

        Parameters
        ----------
        domain :
            One of ``symbolic``, ``numerical``, ``matrix``, ``stats``,
            ``optimization``, ``verification``.
        operation :
            Name of the concrete method (e.g. ``simplify``, ``solve``,
            ``multiply``, ``describe``).
        params :
            Keyword arguments forwarded to the underlying method.
        """
        domain = domain.lower().strip()
        operation = operation.lower().strip()

        registry: dict[str, dict[str, Any]] = {
            "symbolic": {
                "simplify": self.algebra.simplify,
                "expand": self.algebra.expand,
                "factor": self.algebra.factor,
                "collect": self.algebra.collect,
                "substitute": self.algebra.substitute,
                "partial_fraction": self.algebra.partial_fraction,
                "differentiate": self.calculus.differentiate,
                "integrate": self.calculus.integrate,
                "limit": self.calculus.limit,
                "series": self.calculus.series,
                "solve": self.solver.solve,
                "nsolve": self.solver.nsolve,
                "linsolve": self.solver.linsolve,
            },
            "numerical": {
                "evaluate": self.numerical.evaluate,
                "root": self.numerical.root,
                "numerical_integral": self.numerical.numerical_integral,
                "approximate": self.numerical.approximate,
            },
            "matrix": {
                "multiply": self.matrix.multiply,
                "inverse": self.matrix.inverse,
                "determinant": self.matrix.determinant,
                "eigenvalues": self.matrix.eigenvalues,
                "svd": self.matrix.svd,
                "solve_linear": self.matrix.solve_linear,
                "qr": self.matrix.qr,
            },
            "stats": {
                "describe": self.stats.describe,
                "sample": self.stats.sample,
                "pdf_pmf": self.stats.pdf_pmf,
                "cdf": self.stats.cdf,
                "ttest_1samp": self.stats.ttest_1samp,
            },
            "optimization": {
                "minimize": self.optimization.minimize,
                "least_squares": self.optimization.least_squares,
            },
            "verification": {
                "residual": self.verification.residual,
                "classify_exactness": self.verification.classify_exactness,
                "cross_check_matrix_inverse": self.verification.cross_check_matrix_inverse,
            },
        }

        if domain not in registry:
            raise UnsupportedOperationError(
                f"Unknown domain '{domain}'. "
                f"Supported: {sorted(registry.keys())}"
            )
        if operation not in registry[domain]:
            raise UnsupportedOperationError(
                f"Unknown operation '{operation}' in domain '{domain}'. "
                f"Supported: {sorted(registry[domain].keys())}"
            )

        handler = registry[domain][operation]
        return handler(**params)

    # ------------------------------------------------------------------
    # Convenience wrappers (most common operations)
    # ------------------------------------------------------------------

    def simplify(self, expression: str, **kwargs: Any) -> ComputationResult:
        return self.algebra.simplify(expression, **kwargs)

    def expand(self, expression: str, **kwargs: Any) -> ComputationResult:
        return self.algebra.expand(expression, **kwargs)

    def factor(self, expression: str, **kwargs: Any) -> ComputationResult:
        return self.algebra.factor(expression, **kwargs)

    def differentiate(
        self, expression: str, variable: str, **kwargs: Any
    ) -> ComputationResult:
        return self.calculus.differentiate(expression, variable, **kwargs)

    def integrate(
        self, expression: str, variable: str, **kwargs: Any
    ) -> ComputationResult:
        return self.calculus.integrate(expression, variable, **kwargs)

    def solve(
        self,
        equations: str | list[str],
        variables: str | list[str],
        **kwargs: Any,
    ) -> ComputationResult:
        return self.solver.solve(equations, variables, **kwargs)

    def evaluate(
        self, expression: str, substitutions: dict[str, float], **kwargs: Any
    ) -> ComputationResult:
        return self.numerical.evaluate(expression, substitutions, **kwargs)

    def matrix_multiply(
        self,
        a: list[list[float]],
        b: list[list[float]],
        **kwargs: Any,
    ) -> ComputationResult:
        return self.matrix.multiply(a, b, **kwargs)

    def describe(self, data: list[float], **kwargs: Any) -> ComputationResult:
        return self.stats.describe(data, **kwargs)

    def minimize(
        self,
        objective: str,
        variables: list[str],
        x0: list[float],
        **kwargs: Any,
    ) -> ComputationResult:
        return self.optimization.minimize(objective, variables, x0, **kwargs)

    def verify_residual(
        self,
        expression: str,
        substitutions: dict[str, float],
        **kwargs: Any,
    ) -> ComputationResult:
        return self.verification.residual(expression, substitutions, **kwargs)


# Module-level singleton for simple scripts / notebooks
_default_engine: Optional[MOTEngine] = None


def get_engine() -> MOTEngine:
    """Return a process-wide default MOTEngine instance."""
    global _default_engine
    if _default_engine is None:
        _default_engine = MOTEngine()
    return _default_engine