"""Matrix arithmetic, decompositions and linear algebra."""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np
import sympy as sp
from numpy.linalg import LinAlgError

from ae.mot.core.errors import DimensionLimitError, ExpressionError
from ae.mot.core.safety import ExpressionLimits, check_matrix_dims
from ae.mot.core.types import (
    ComputationResult,
    ResultKind,
    Timer,
    new_metadata,
)
from ae.mot.symbolic.algebra import _finish_meta


_ALLOWED_BACKENDS = frozenset({"numpy", "sympy"})


class MatrixEngine:
    """Matrix operations with both symbolic (SymPy) and numeric (NumPy) backends."""

    def __init__(self, max_dim: int = 64) -> None:
        self.max_dim = max_dim

    def _validate_backend(self, backend: str) -> str:
        b = (backend or "").lower().strip()
        if b not in _ALLOWED_BACKENDS:
            raise ExpressionError(
                f"Invalid matrix backend '{backend}'. Allowed: {sorted(_ALLOWED_BACKENDS)}"
            )
        return b

    def _peek_shape(self, data: Sequence[Sequence[Any]]) -> tuple[int, int]:
        """Validate dimensions from the outer sequence before materialising arrays."""
        if not isinstance(data, (list, tuple)) or not data:
            raise ExpressionError("Matrix data must be a non-empty sequence of rows")
        rows = len(data)
        first = data[0]
        if not isinstance(first, (list, tuple)):
            raise ExpressionError("Matrix data must be two-dimensional")
        cols = len(first)
        # Cheap structural check before allocating
        for i, row in enumerate(data):
            if not isinstance(row, (list, tuple)) or len(row) != cols:
                raise ExpressionError(
                    f"Ragged matrix: row 0 has {cols} cols, row {i} differs"
                )
        check_matrix_dims(rows, cols, self.max_dim)
        return rows, cols

    def _to_numpy(self, data: Sequence[Sequence[float | int]]) -> np.ndarray:
        self._peek_shape(data)  # dimension check *before* allocation
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2:
            raise ExpressionError("Matrix data must be two-dimensional")
        return arr

    def _to_sympy(self, data: Sequence[Sequence[Any]]) -> sp.Matrix:
        self._peek_shape(data)  # dimension check *before* allocation
        return sp.Matrix(data)

    def multiply(
        self,
        a: Sequence[Sequence[float | int]],
        b: Sequence[Sequence[float | int]],
        *,
        backend: str = "numpy",
    ) -> ComputationResult:
        """Matrix multiplication."""
        meta = new_metadata(
            domain="matrix",
            operation="multiply",
            method=f"{backend}.dot / *",
            inputs={"a_shape": _shape(a), "b_shape": _shape(b), "backend": backend},
            is_exact=(backend == "sympy"),
        )
        with Timer() as t:
            try:
                backend = self._validate_backend(backend)
                if backend == "sympy":
                    A = self._to_sympy(a)
                    B = self._to_sympy(b)
                    C = A * B
                    value = C
                    display = str(C)
                    latex = sp.latex(C)
                    kind = ResultKind.EXACT
                else:
                    A = self._to_numpy(a)
                    B = self._to_numpy(b)
                    C = A @ B
                    value = C
                    display = str(C.tolist())
                    latex = None
                    kind = ResultKind.NUMERICAL
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def inverse(
        self,
        data: Sequence[Sequence[float | int]],
        *,
        backend: str = "numpy",
    ) -> ComputationResult:
        """Matrix inverse."""
        meta = new_metadata(
            domain="matrix",
            operation="inverse",
            method=f"{backend}.inv",
            inputs={"shape": _shape(data), "backend": backend},
            is_exact=(backend == "sympy"),
        )
        with Timer() as t:
            try:
                backend = self._validate_backend(backend)
                if backend == "sympy":
                    M = self._to_sympy(data)
                    inv = M.inv()
                    value = inv
                    display = str(inv)
                    latex = sp.latex(inv)
                    kind = ResultKind.EXACT
                else:
                    M = self._to_numpy(data)
                    inv = np.linalg.inv(M)
                    value = inv
                    display = str(inv.tolist())
                    latex = None
                    kind = ResultKind.NUMERICAL
                success = True
                error = None
            except LinAlgError as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = f"Singular matrix: {exc}"
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def determinant(
        self,
        data: Sequence[Sequence[float | int]],
        *,
        backend: str = "numpy",
    ) -> ComputationResult:
        """Compute the determinant."""
        meta = new_metadata(
            domain="matrix",
            operation="determinant",
            method=f"{backend}.det",
            inputs={"shape": _shape(data), "backend": backend},
            is_exact=(backend == "sympy"),
        )
        with Timer() as t:
            try:
                backend = self._validate_backend(backend)
                if backend == "sympy":
                    M = self._to_sympy(data)
                    det = M.det()
                    value = det
                    display = str(det)
                    latex = sp.latex(det)
                    kind = ResultKind.EXACT
                else:
                    M = self._to_numpy(data)
                    det = float(np.linalg.det(M))
                    value = det
                    display = str(det)
                    latex = None
                    kind = ResultKind.NUMERICAL
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def eigenvalues(
        self,
        data: Sequence[Sequence[float | int]],
        *,
        backend: str = "numpy",
    ) -> ComputationResult:
        """Compute eigenvalues (and eigenvectors for numeric backend)."""
        meta = new_metadata(
            domain="matrix",
            operation="eigenvalues",
            method=f"{backend}.eig",
            inputs={"shape": _shape(data), "backend": backend},
            is_exact=(backend == "sympy"),
        )
        with Timer() as t:
            try:
                backend = self._validate_backend(backend)
                if backend == "sympy":
                    M = self._to_sympy(data)
                    ev = M.eigenvals()
                    value = ev
                    display = str(ev)
                    latex = sp.latex(ev)
                    kind = ResultKind.EXACT
                    secondary = {"eigenvects": str(M.eigenvects())}
                else:
                    M = self._to_numpy(data)
                    w, v = np.linalg.eig(M)
                    value = {"eigenvalues": w.tolist(), "eigenvectors": v.tolist()}
                    display = f"eigenvalues={w.tolist()}"
                    latex = None
                    kind = ResultKind.NUMERICAL
                    secondary = None
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
                secondary = None
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error, secondary=secondary,
        )

    def svd(
        self,
        data: Sequence[Sequence[float | int]],
    ) -> ComputationResult:
        """Singular value decomposition (numeric)."""
        meta = new_metadata(
            domain="matrix",
            operation="svd",
            method="numpy.linalg.svd",
            inputs={"shape": _shape(data)},
            is_exact=False,
        )
        with Timer() as t:
            try:
                M = self._to_numpy(data)
                U, S, Vh = np.linalg.svd(M, full_matrices=False)
                value = {
                    "U": U.tolist(),
                    "S": S.tolist(),
                    "Vh": Vh.tolist(),
                }
                display = f"singular values={S.tolist()}"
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

    def solve_linear(
        self,
        a: Sequence[Sequence[float | int]],
        b: Sequence[float | int],
        *,
        backend: str = "numpy",
    ) -> ComputationResult:
        """Solve Ax = b."""
        meta = new_metadata(
            domain="matrix",
            operation="solve_linear",
            method=f"{backend}.solve",
            inputs={"a_shape": _shape(a), "b_len": len(b), "backend": backend},
            is_exact=(backend == "sympy"),
        )
        with Timer() as t:
            try:
                backend = self._validate_backend(backend)
                if backend == "sympy":
                    A = self._to_sympy(a)
                    B = sp.Matrix(b)
                    x = A.solve(B)
                    value = x
                    display = str(x)
                    latex = sp.latex(x)
                    kind = ResultKind.EXACT
                else:
                    A = self._to_numpy(a)
                    B = np.asarray(b, dtype=float)
                    x = np.linalg.solve(A, B)
                    value = x.tolist()
                    display = str(value)
                    latex = None
                    kind = ResultKind.NUMERICAL
                success = True
                error = None
            except Exception as exc:
                success = False
                value = None
                display = ""
                latex = None
                kind = ResultKind.ERROR
                error = str(exc)
        meta = _finish_meta(meta, t.elapsed_ms, success)
        return ComputationResult(
            success=success, value=value, kind=kind, display=display,
            latex=latex, metadata=meta, error=error,
        )

    def qr(
        self,
        data: Sequence[Sequence[float | int]],
    ) -> ComputationResult:
        """QR decomposition (numeric)."""
        meta = new_metadata(
            domain="matrix",
            operation="qr",
            method="numpy.linalg.qr",
            inputs={"shape": _shape(data)},
            is_exact=False,
        )
        with Timer() as t:
            try:
                M = self._to_numpy(data)
                Q, R = np.linalg.qr(M)
                value = {"Q": Q.tolist(), "R": R.tolist()}
                display = f"Q shape={Q.shape}, R shape={R.shape}"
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


def _shape(data: Sequence[Sequence[Any]]) -> tuple[int, int]:
    rows = len(data)
    cols = len(data[0]) if rows else 0
    return (rows, cols)