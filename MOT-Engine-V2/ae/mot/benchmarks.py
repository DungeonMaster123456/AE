"""
Representative workload benchmarks for MOT.

Run with:
    python -m ae.mot.benchmarks
"""

from __future__ import annotations

import time
from typing import Callable

from ae.mot.engine import MOTEngine


def _timeit(fn: Callable[[], None], repeats: int = 5) -> float:
    # Warm-up
    fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return sum(times) / len(times) * 1000.0  # ms


def run_benchmarks() -> dict[str, float]:
    engine = MOTEngine()
    results: dict[str, float] = {}

    results["simplify_trig"] = _timeit(
        lambda: engine.simplify("sin(x)**2 + cos(x)**2")
    )
    results["expand_poly"] = _timeit(
        lambda: engine.expand("(x + y + z)**6")
    )
    results["diff_high"] = _timeit(
        lambda: engine.differentiate("sin(x)*exp(x)*x**5", "x", order=3)
    )
    results["integrate_rational"] = _timeit(
        lambda: engine.integrate("1/(x**2 + 1)", "x")
    )
    results["solve_cubic"] = _timeit(
        lambda: engine.solve("x**3 - 6*x**2 + 11*x - 6", "x")
    )
    results["matrix_multiply_32"] = _timeit(
        lambda: engine.matrix.multiply(
            [[float(i + j) for j in range(32)] for i in range(32)],
            [[float(i * j) for j in range(32)] for i in range(32)],
        )
    )
    results["matrix_inverse_16"] = _timeit(
        lambda: engine.matrix.inverse(
            [[float(1 if i == j else 0.01 * (i + j)) for j in range(16)] for i in range(16)]
        )
    )
    results["eigenvalues_20"] = _timeit(
        lambda: engine.matrix.eigenvalues(
            [[float(1 if i == j else 0.1) for j in range(20)] for i in range(20)]
        )
    )
    results["stats_describe_10k"] = _timeit(
        lambda: engine.describe(list(range(10_000)))
    )
    results["optimize_rosenbrock"] = _timeit(
        lambda: engine.minimize(
            "(1-x)**2 + 100*(y-x**2)**2", ["x", "y"], [0.0, 0.0]
        )
    )
    results["numerical_integral"] = _timeit(
        lambda: engine.numerical.numerical_integral("exp(-x**2)", "x", -2.0, 2.0)
    )

    return results


if __name__ == "__main__":
    print("MOT V1 — Representative Benchmarks (mean of 5 runs, ms)")
    print("-" * 55)
    for name, ms in sorted(run_benchmarks().items()):
        print(f"  {name:30s}  {ms:8.2f} ms")
    print("-" * 55)