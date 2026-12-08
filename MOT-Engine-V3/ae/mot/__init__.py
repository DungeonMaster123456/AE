"""
MOT — Mathematical Operations Thinker

A dedicated mathematical computation subsystem for Artificial Excellence (AE).
Provides symbolic, numerical, matrix, statistical and optimization capabilities
with strict safety, verification and rich computation metadata.

Public entry point:
    from ae.mot import MOTEngine
    engine = MOTEngine()
    result = engine.compute("symbolic", "solve", {"equations": "x**2 - 4", "variables": "x"})
"""

from ae.mot.engine import MOTEngine
from ae.mot.core.types import ComputationResult, ResultKind, ComputationMetadata
from ae.mot.core.errors import (
    MOTError,
    ExpressionError,
    ComplexityLimitError,
    DimensionLimitError,
    UnsupportedOperationError,
    VerificationError,
)

__all__ = [
    "MOTEngine",
    "ComputationResult",
    "ResultKind",
    "ComputationMetadata",
    "MOTError",
    "ExpressionError",
    "ComplexityLimitError",
    "DimensionLimitError",
    "UnsupportedOperationError",
    "VerificationError",
]

__version__ = "1.0.0"