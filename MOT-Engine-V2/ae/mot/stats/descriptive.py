"""Descriptive statistics, distributions and sampling."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
from scipy import stats as scipy_stats

from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)
from ae.mot.symbolic.algebra import _finish_meta


class StatsEngine:
    """Probability distributions, sampling and descriptive statistics."""

    def describe(
        self,
        data: Sequence[float | int],
    ) -> ComputationResult:
        """
        Compute a comprehensive set of descriptive statistics.

        Returns mean, std, var, min, max, median, quantiles, skew, kurtosis.
        """
        meta = new_metadata(
            domain="stats",
            operation="describe",
            method="numpy / scipy.stats",
            inputs={"n": len(data)},
            is_exact=False,
        )
        with Timer() as t:
            try:
                arr = np.asarray(data, dtype=float)
                if arr.size == 0:
                    raise ValueError("Data must not be empty")
                if not np.all(np.isfinite(arr)):
                    n_nan = int(np.isnan(arr).sum())
                    n_inf = int(np.isinf(arr).sum())
                    raise ValueError(
                        f"Data contains non-finite values "
                        f"(NaN={n_nan}, Inf={n_inf}). "
                        "Remove or impute them before calling describe()."
                    )
                result = {
                    "n": int(arr.size),
                    "mean": float(np.mean(arr)),
                    "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
                    "var": float(np.var(arr, ddof=1)) if arr.size > 1 else 0.0,
                    "min": float(np.min(arr)),
                    "max": float(np.max(arr)),
                    "median": float(np.median(arr)),
                    "q25": float(np.percentile(arr, 25)),
                    "q75": float(np.percentile(arr, 75)),
                    "skew": float(scipy_stats.skew(arr)) if arr.size > 2 else 0.0,
                    "kurtosis": float(scipy_stats.kurtosis(arr)) if arr.size > 3 else 0.0,
                }
                display = (
                    f"n={result['n']}, mean={result['mean']:.6g}, "
                    f"std={result['std']:.6g}, median={result['median']:.6g}"
                )
                kind = ResultKind.NUMERICAL
                success = True
                error = None
                value = result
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

    def sample(
        self,
        distribution: str,
        size: int,
        *,
        params: Optional[dict[str, float]] = None,
        seed: Optional[int] = None,
    ) -> ComputationResult:
        """
        Draw random samples from a named distribution.

        Supported distributions (SciPy names):
        norm, uniform, expon, gamma, beta, poisson, binom, t, chi2, lognorm …
        """
        if size < 1 or size > 1_000_000:
            return ComputationResult(
                success=False,
                value=None,
                kind=ResultKind.ERROR,
                display="",
                metadata=new_metadata(
                    domain="stats",
                    operation="sample",
                    method="scipy.stats",
                    inputs={"distribution": distribution, "size": size},
                ),
                error="Sample size must be between 1 and 1_000_000",
            )

        meta = new_metadata(
            domain="stats",
            operation="sample",
            method=f"scipy.stats.{distribution}.rvs",
            inputs={
                "distribution": distribution,
                "size": size,
                "params": params or {},
                "seed": seed,
            },
            is_exact=False,
            extra={"seed": seed},
        )
        with Timer() as t:
            try:
                rng = np.random.default_rng(seed)
                dist = getattr(scipy_stats, distribution, None)
                if dist is None:
                    raise ValueError(f"Unknown distribution: {distribution}")
                params = params or {}
                samples = dist.rvs(size=size, random_state=rng, **params)
                value = samples.tolist() if hasattr(samples, "tolist") else list(samples)
                display = f"{size} samples from {distribution}"
                kind = ResultKind.NUMERICAL
                success = True
                error = None
                secondary = {
                    "mean": float(np.mean(samples)),
                    "std": float(np.std(samples)),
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

    def pdf_pmf(
        self,
        distribution: str,
        x: float | Sequence[float],
        *,
        params: Optional[dict[str, float]] = None,
    ) -> ComputationResult:
        """Evaluate the PDF (continuous) or PMF (discrete) of a distribution."""
        meta = new_metadata(
            domain="stats",
            operation="pdf_pmf",
            method=f"scipy.stats.{distribution}",
            inputs={"distribution": distribution, "x": x, "params": params or {}},
            is_exact=False,
        )
        with Timer() as t:
            try:
                dist = getattr(scipy_stats, distribution, None)
                if dist is None:
                    raise ValueError(f"Unknown distribution: {distribution}")
                params = params or {}
                # Prefer pdf, fall back to pmf
                if hasattr(dist, "pdf"):
                    result = dist.pdf(x, **params)
                elif hasattr(dist, "pmf"):
                    result = dist.pmf(x, **params)
                else:
                    raise ValueError(f"Distribution {distribution} has neither pdf nor pmf")
                if np.isscalar(result):
                    value = float(result)
                else:
                    value = np.asarray(result).tolist()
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

    def cdf(
        self,
        distribution: str,
        x: float | Sequence[float],
        *,
        params: Optional[dict[str, float]] = None,
    ) -> ComputationResult:
        """Evaluate the CDF of a distribution."""
        meta = new_metadata(
            domain="stats",
            operation="cdf",
            method=f"scipy.stats.{distribution}.cdf",
            inputs={"distribution": distribution, "x": x, "params": params or {}},
            is_exact=False,
        )
        with Timer() as t:
            try:
                dist = getattr(scipy_stats, distribution, None)
                if dist is None:
                    raise ValueError(f"Unknown distribution: {distribution}")
                params = params or {}
                result = dist.cdf(x, **params)
                if np.isscalar(result):
                    value = float(result)
                else:
                    value = np.asarray(result).tolist()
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

    def ttest_1samp(
        self,
        data: Sequence[float | int],
        popmean: float,
    ) -> ComputationResult:
        """One-sample t-test."""
        meta = new_metadata(
            domain="stats",
            operation="ttest_1samp",
            method="scipy.stats.ttest_1samp",
            inputs={"n": len(data), "popmean": popmean},
            is_exact=False,
        )
        with Timer() as t:
            try:
                arr = np.asarray(data, dtype=float)
                stat, pvalue = scipy_stats.ttest_1samp(arr, popmean)
                value = {"statistic": float(stat), "pvalue": float(pvalue)}
                display = f"t={stat:.6g}, p={pvalue:.6g}"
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