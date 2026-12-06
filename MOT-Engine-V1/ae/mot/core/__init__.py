"""Core types, errors and safety utilities for MOT."""

from ae.mot.core.types import ComputationResult, ResultKind, ComputationMetadata
from ae.mot.core.errors import (
    MOTError,
    ExpressionError,
    ComplexityLimitError,
    DimensionLimitError,
    UnsupportedOperationError,
    VerificationError,
)
from ae.mot.core.safety import SafeEvaluator, ExpressionLimits

__all__ = [
    "ComputationResult",
    "ResultKind",
    "ComputationMetadata",
    "MOTError",
    "ExpressionError",
    "ComplexityLimitError",
    "DimensionLimitError",
    "UnsupportedOperationError",
    "VerificationError",
    "SafeEvaluator",
    "ExpressionLimits",
]