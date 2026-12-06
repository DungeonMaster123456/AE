# MOT — Mathematical Operations Thinker (V1)

Dedicated mathematical computation subsystem for **Artificial Excellence (AE)**.

## Architecture

```
ae/mot/
├── engine.py              # Public façade (MOTEngine)
├── core/
│   ├── types.py           # ComputationResult, Metadata, ResultKind
│   ├── errors.py          # MOT exception hierarchy
│   └── safety.py          # AST-based SafeEvaluator (no eval/exec)
├── symbolic/
│   ├── algebra.py         # simplify, expand, factor, subs, apart
│   ├── calculus.py        # diff, integrate, limit, series
│   └── solver.py          # solve, nsolve, linsolve
├── numerical/
│   └── approx.py          # evaluate, root finding, numerical integration
├── matrix/
│   └── operations.py      # multiply, inv, det, eig, svd, qr, solve
├── stats/
│   └── descriptive.py     # describe, sample, pdf/cdf, t-test
├── optimization/
│   └── optimizers.py      # minimize, least_squares
└── verification/
    └── checks.py          # residual checks, exactness classification
```

## Safety

- All user expressions pass through a restricted AST visitor.
- `eval()` / `exec()` are never used on user input.
- Hard limits on node count, nesting depth, string length and matrix dimensions.
- Only a curated set of mathematical functions is permitted.

## Quick start

```python
from ae.mot import MOTEngine

engine = MOTEngine()

# Symbolic
r = engine.simplify("sin(x)**2 + cos(x)**2")
print(r.display)          # 1
print(r.kind)             # ResultKind.EXACT

# Solve
r = engine.solve("x**2 - 4", "x")
print(r.display)

# Matrix
r = engine.matrix.inverse([[4, 7], [2, 6]])
print(r.display)

# Stats
r = engine.describe([1, 2, 3, 4, 5])
print(r.value["mean"])

# Optimization
r = engine.minimize("(x-3)**2", ["x"], [0.0])
print(r.value["x"])

# Generic dispatch (for BBB)
r = engine.compute("symbolic", "differentiate", {
    "expression": "x**3",
    "variable": "x",
})
```

## Integration notes for BBB / OHAT

- Instantiate a single `MOTEngine` (or use `get_engine()`).
- Prefer the typed methods or the generic `compute(domain, operation, params)` dispatcher.
- Every result carries a `ComputationMetadata` object with timing, assumptions, precision and a unique computation ID.
- Never pass untrusted strings to any path other than the public MOT API.

## Running tests

```bash
pytest tests/mot/ -v
```

## Benchmarks

```bash
python -m ae.mot.benchmarks
```
