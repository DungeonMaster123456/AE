"""Exception hierarchy for MOT."""

from __future__ import annotations


class MOTError(Exception):
    """Base exception for all MOT errors."""

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ExpressionError(MOTError):
    """Raised when a mathematical expression is invalid, unsafe or cannot be parsed."""


class ComplexityLimitError(MOTError):
    """Raised when an expression exceeds configured complexity limits."""


class DimensionLimitError(MOTError):
    """Raised when matrix / array dimensions exceed configured limits."""


class UnsupportedOperationError(MOTError):
    """Raised when the requested operation is not supported by MOT."""


class VerificationError(MOTError):
    """Raised when an independent verification of a result fails."""


class TimeoutError(MOTError):  # noqa: A001 – deliberate name
    """Raised when a computation exceeds its time budget."""


class NumericalInstabilityError(MOTError):
    """Raised when a numerical algorithm detects instability or non-convergence."""