"""Core data types for MOT computation results and metadata."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any, Optional
import time
import uuid


class ResultKind(str, Enum):
    """Classification of a mathematical result."""

    EXACT = "exact"
    APPROXIMATE = "approximate"
    NUMERICAL = "numerical"
    SYMBOLIC = "symbolic"
    MIXED = "mixed"
    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    ERROR = "error"


@dataclass(frozen=True)
class ComputationMetadata:
    """
    Rich metadata attached to every MOT computation.

    Attributes:
        computation_id: Unique identifier for this computation.
        domain: High-level domain (symbolic, numerical, matrix, stats, optimization).
        operation: Specific operation name.
        method: Concrete algorithm / method used.
        inputs: Serialisable description of inputs (safe, no large arrays).
        assumptions: Explicit mathematical assumptions made.
        precision: Requested or achieved precision (digits or tolerance).
        execution_time_ms: Wall-clock time in milliseconds.
        is_exact: Whether the primary result is mathematically exact.
        verified: Whether an independent verification passed.
        residual: Optional residual / error measure from verification.
        reproducibility: Hints for reproducing the result (seed, library versions…).
        extra: Arbitrary additional metadata.
    """

    computation_id: str
    domain: str
    operation: str
    method: str
    inputs: dict[str, Any]
    assumptions: list[str] = field(default_factory=list)
    precision: Optional[str] = None
    execution_time_ms: float = 0.0
    is_exact: bool = False
    verified: bool = False
    residual: Optional[float | str] = None
    reproducibility: dict[str, Any] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation."""
        d = asdict(self)
        return d


@dataclass
class ComputationResult:
    """
    Standard result container returned by all MOT public operations.

    Attributes:
        success: Whether the computation completed without error.
        value: Primary result (SymPy object, numpy array, float, dict, …).
        kind: Classification of the result.
        display: Human-readable string representation.
        latex: Optional LaTeX representation.
        metadata: Full computation metadata.
        error: Error message if success is False.
        secondary: Optional secondary results (e.g. steps, intermediate values).
    """

    success: bool
    value: Any
    kind: ResultKind
    display: str
    metadata: ComputationMetadata
    latex: Optional[str] = None
    error: Optional[str] = None
    secondary: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation (value may still be complex)."""
        return {
            "success": self.success,
            "value": _safe_serialize(self.value),
            "kind": self.kind.value,
            "display": self.display,
            "latex": self.latex,
            "error": self.error,
            "secondary": self.secondary,
            "metadata": self.metadata.to_dict(),
        }


def _safe_serialize(obj: Any) -> Any:
    """Best-effort conversion of common mathematical objects to plain Python."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, complex):
        return {"real": obj.real, "imag": obj.imag}
    if isinstance(obj, (list, tuple)):
        return [_safe_serialize(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _safe_serialize(v) for k, v in obj.items()}
    # SymPy
    try:
        import sympy as sp
        if isinstance(obj, sp.Basic):
            return str(obj)
        if isinstance(obj, (sp.Matrix, sp.ImmutableMatrix)):
            return [[str(x) for x in row] for row in obj.tolist()]
    except Exception:
        pass
    # NumPy
    try:
        import numpy as np
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
    except Exception:
        pass
    return str(obj)


def new_metadata(
    domain: str,
    operation: str,
    method: str,
    inputs: dict[str, Any],
    *,
    assumptions: Optional[list[str]] = None,
    precision: Optional[str] = None,
    is_exact: bool = False,
    extra: Optional[dict[str, Any]] = None,
) -> ComputationMetadata:
    """Factory that creates a ComputationMetadata with a fresh ID and start time."""
    return ComputationMetadata(
        computation_id=str(uuid.uuid4()),
        domain=domain,
        operation=operation,
        method=method,
        inputs=inputs,
        assumptions=assumptions or [],
        precision=precision,
        is_exact=is_exact,
        extra=extra or {},
        reproducibility={
            "python": "3.12",
            "mot_version": "1.0.0",
        },
    )


class Timer:
    """Simple context manager for measuring wall-clock time in milliseconds."""

    def __init__(self) -> None:
        self.start: float = 0.0
        self.elapsed_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed_ms = (time.perf_counter() - self.start) * 1000.0