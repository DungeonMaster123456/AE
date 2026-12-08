"""
Pure AST → SymPy converter.

Never calls eval() or SymPy's parse_expr() (which itself uses eval).
Only constructs SymPy objects from a previously validated AST.
"""

from __future__ import annotations

import ast
import operator
from typing import Any

import sympy as sp

from ae.mot.core.errors import ExpressionError


# Binary operators → SymPy / Python callables
_BINOPS: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARYOPS: dict[type, Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Comparison operators
_CMPOPS: dict[type, Any] = {
    ast.Eq: sp.Eq,
    ast.NotEq: sp.Ne,
    ast.Lt: sp.Lt,
    ast.LtE: sp.Le,
    ast.Gt: sp.Gt,
    ast.GtE: sp.Ge,
}


class ASTConverter:
    """
    Convert a validated Python AST into a SymPy expression.

    The AST must already have been checked by ``_SafeNodeVisitor``.
    This class only builds SymPy objects; it does not re-validate safety.
    """

    def __init__(
        self,
        namespace: dict[str, Any],
        symbols: dict[str, sp.Symbol] | None = None,
        *,
        max_exponent: int = 10_000,
        max_result_bits: int = 65_536,
    ) -> None:
        self.namespace = namespace
        self.symbols: dict[str, sp.Symbol] = dict(symbols or {})
        self.max_exponent = max_exponent
        self.max_result_bits = max_result_bits

    def convert(self, tree: ast.AST) -> Any:
        """Entry point: accept a Module / Expression / Expr node."""
        if isinstance(tree, ast.Module):
            if len(tree.body) != 1:
                raise ExpressionError("Only a single expression is allowed")
            return self.convert(tree.body[0])
        if isinstance(tree, ast.Expression):
            return self.convert(tree.body)
        if isinstance(tree, ast.Expr):
            return self.convert(tree.value)
        return self._convert_node(tree)

    def _check_result_size(self, value: Any) -> Any:
        """Reject concrete integers that exceed the result bit budget."""
        try:
            if isinstance(value, sp.Integer):
                bits = int(value).bit_length()
                if bits > self.max_result_bits:
                    from ae.mot.core.errors import ComplexityLimitError
                    raise ComplexityLimitError(
                        f"Integer result exceeds bit limit "
                        f"({bits} > {self.max_result_bits})"
                    )
            elif isinstance(value, int):
                bits = value.bit_length()
                if bits > self.max_result_bits:
                    from ae.mot.core.errors import ComplexityLimitError
                    raise ComplexityLimitError(
                        f"Integer result exceeds bit limit "
                        f"({bits} > {self.max_result_bits})"
                    )
        except (TypeError, ValueError, OverflowError):
            pass
        return value

    def _convert_node(self, node: ast.AST) -> Any:
        method = getattr(self, f"_c_{node.__class__.__name__}", None)
        if method is None:
            raise ExpressionError(f"Unsupported AST node during conversion: {type(node).__name__}")
        return method(node)

    # --- literals & names ---

    def _c_Constant(self, node: ast.Constant) -> Any:
        val = node.value
        if isinstance(val, bool):
            # bool is subclass of int; treat as Integer
            return sp.Integer(int(val))
        if isinstance(val, int):
            return sp.Integer(val)
        if isinstance(val, float):
            return sp.Float(val)
        if isinstance(val, complex):
            return sp.Float(val.real) + sp.I * sp.Float(val.imag)
        raise ExpressionError(f"Unsupported constant: {type(val).__name__}")

    def _c_Name(self, node: ast.Name) -> Any:
        name = node.id
        if name in self.symbols:
            return self.symbols[name]
        if name in self.namespace:
            obj = self.namespace[name]
            # Constants / callables from namespace
            if callable(obj) and not isinstance(obj, type):
                # Bare function name without call — not valid as value
                # but some constants are not callable
                pass
            # Prefer returning the object if it's a SymPy expression / number
            if isinstance(obj, (sp.Basic, int, float, complex)):
                return obj
            # Known constant-like names
            if name in ("pi", "E", "I", "oo", "zoo", "nan"):
                return obj
            # Otherwise treat as a free symbol
        # Create / cache a real symbol
        if name not in self.symbols:
            self.symbols[name] = sp.Symbol(name)
        return self.symbols[name]

    # --- operators ---

    def _c_BinOp(self, node: ast.BinOp) -> Any:
        left = self._convert_node(node.left)
        right = self._convert_node(node.right)
        op_type = type(node.op)
        op = _BINOPS.get(op_type)
        if op is None:
            raise ExpressionError(f"Unsupported binary operator: {op_type.__name__}")

        # Bound concrete exponentiation before evaluating
        if op_type is ast.Pow:
            self._guard_pow(left, right)

        result = op(left, right)
        return self._check_result_size(result)

    def _guard_pow(self, base: Any, exp: Any) -> None:
        """Reject enormous concrete powers before they allocate memory."""
        from ae.mot.core.errors import ComplexityLimitError

        try:
            # Only guard when both sides are concrete numbers
            if isinstance(exp, (int, sp.Integer)):
                e = int(exp)
                if abs(e) > self.max_exponent:
                    raise ComplexityLimitError(
                        f"Exponent {e} exceeds max_exponent ({self.max_exponent})"
                    )
                if isinstance(base, (int, sp.Integer)):
                    b = abs(int(base))
                    if b >= 2 and e > 0:
                        # Estimated bits of b**e ≈ e * log2(b)
                        import math
                        est_bits = int(e * math.log2(b)) + 1
                        if est_bits > self.max_result_bits:
                            raise ComplexityLimitError(
                                f"Power result would exceed bit limit "
                                f"(~{est_bits} > {self.max_result_bits})"
                            )
        except ComplexityLimitError:
            raise
        except Exception:
            pass  # symbolic — allow unevaluated Pow

    def _c_UnaryOp(self, node: ast.UnaryOp) -> Any:
        operand = self._convert_node(node.operand)
        op = _UNARYOPS.get(type(node.op))
        if op is None:
            raise ExpressionError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op(operand)

    def _c_Compare(self, node: ast.Compare) -> Any:
        # Support a single comparison for equations / inequalities
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise ExpressionError("Only single comparisons are supported")
        left = self._convert_node(node.left)
        right = self._convert_node(node.comparators[0])
        op_type = type(node.ops[0])
        ctor = _CMPOPS.get(op_type)
        if ctor is None:
            raise ExpressionError(f"Unsupported comparison: {op_type.__name__}")
        return ctor(left, right)

    def _c_Call(self, node: ast.Call) -> Any:
        if not isinstance(node.func, ast.Name):
            raise ExpressionError("Only simple function calls are allowed")
        fname = node.func.id
        if fname not in self.namespace:
            raise ExpressionError(f"Unknown function: {fname}")
        func = self.namespace[fname]
        args = [self._convert_node(a) for a in node.args]
        kwargs = {kw.arg: self._convert_node(kw.value) for kw in node.keywords if kw.arg}
        try:
            result = func(*args, **kwargs)
        except ExpressionError:
            raise
        except Exception as exc:
            # Re-raise dimension / complexity errors with their original type
            from ae.mot.core.errors import ComplexityLimitError, DimensionLimitError
            if isinstance(exc, (ComplexityLimitError, DimensionLimitError)):
                raise
            raise ExpressionError(f"Error calling {fname}: {exc}") from exc
        return self._check_result_size(result)

    def _c_List(self, node: ast.List) -> list:
        return [self._convert_node(elt) for elt in node.elts]

    def _c_Tuple(self, node: ast.Tuple) -> tuple:
        return tuple(self._convert_node(elt) for elt in node.elts)
