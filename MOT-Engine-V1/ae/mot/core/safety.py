"""
Safe evaluation of mathematical expressions.

Uses a restricted AST visitor. Never calls eval() or exec() on user input.
"""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Any, Callable

import sympy as sp

from ae.mot.core.errors import ComplexityLimitError, ExpressionError


@dataclass(frozen=True)
class ExpressionLimits:
    """Hard limits applied to every user-supplied expression."""

    max_nodes: int = 200
    max_depth: int = 20
    max_string_length: int = 2_000
    max_matrix_dim: int = 64
    max_integer_bits: int = 4_096
    allowed_functions: frozenset[str] = frozenset(
        {
            # Arithmetic & elementary
            "Abs", "abs", "sign", "sqrt", "cbrt", "root",
            "exp", "log", "ln", "log10", "log2",
            "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
            "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
            "sec", "csc", "cot",
            "floor", "ceiling", "ceil", "frac", "Mod", "mod",
            "factorial", "binomial", "gcd", "lcm",
            "Min", "Max", "min", "max",
            "re", "im", "conjugate", "arg",
            "Heaviside", "DiracDelta",
            # Calculus helpers (used internally after parsing)
            "diff", "Derivative", "Integral", "integrate",
            "Sum", "Product", "limit", "Limit",
            # Linear algebra helpers
            "Matrix", "eye", "zeros", "ones", "diag", "Determinant",
            "trace", "Transpose", "adjoint",
            # Special
            "pi", "E", "I", "oo", "zoo", "nan",
            "Rational", "Integer", "Float", "Symbol",
        }
    )


# Mapping of safe binary / unary operators
_BINOPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.BitXor: operator.xor,  # used by sympy for XOR in some contexts; we map carefully
}

_UNARYOPS: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class _SafeNodeVisitor(ast.NodeVisitor):
    """Walk an AST and reject anything outside the allowed mathematical subset."""

    def __init__(self, limits: ExpressionLimits) -> None:
        self.limits = limits
        self.node_count = 0
        self.max_depth_seen = 0
        self._current_depth = 0

    def generic_visit(self, node: ast.AST) -> None:
        self.node_count += 1
        if self.node_count > self.limits.max_nodes:
            raise ComplexityLimitError(
                f"Expression exceeds maximum node count ({self.limits.max_nodes})",
                details={"nodes": self.node_count},
            )
        super().generic_visit(node)

    def visit(self, node: ast.AST, depth: int = 0) -> Any:  # type: ignore[override]
        if depth > self.limits.max_depth:
            raise ComplexityLimitError(
                f"Expression exceeds maximum nesting depth ({self.limits.max_depth})",
                details={"depth": depth},
            )
        self.max_depth_seen = max(self.max_depth_seen, depth)
        self.node_count += 1
        if self.node_count > self.limits.max_nodes:
            raise ComplexityLimitError(
                f"Expression exceeds maximum node count ({self.limits.max_nodes})",
                details={"nodes": self.node_count},
            )

        method = "visit_" + node.__class__.__name__
        visitor = getattr(self, method, self.generic_visit)
        return visitor(node)

    # --- Allowed nodes ---

    def visit_Module(self, node: ast.Module) -> None:
        if len(node.body) != 1:
            raise ExpressionError("Only a single expression is allowed")
        self._current_depth = 0
        self.visit(node.body[0], depth=0)

    def visit_Expr(self, node: ast.Expr) -> None:
        self._current_depth = 0
        self.visit(node.value, depth=0)

    def visit_Expression(self, node: ast.Expression) -> None:
        self._current_depth = 0
        self.visit(node.body, depth=0)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, (int, float, complex)):
            if isinstance(node.value, int) and node.value.bit_length() > self.limits.max_integer_bits:
                raise ComplexityLimitError(
                    f"Integer exceeds bit limit ({self.limits.max_integer_bits})",
                )
            return
        if isinstance(node.value, str):
            raise ExpressionError("String literals are not allowed in mathematical expressions")
        raise ExpressionError(f"Unsupported constant type: {type(node.value).__name__}")

    def visit_Name(self, node: ast.Name) -> None:
        if not isinstance(node.ctx, ast.Load):
            raise ExpressionError("Only variable reads are allowed")
        # Symbols and known constants are fine; unknown names become Symbols later
        return

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if type(node.op) not in _BINOPS:
            raise ExpressionError(f"Operator {type(node.op).__name__} is not allowed")
        # depth is tracked by the overridden visit(); children get depth+1 via a helper
        self._visit_child(node.left)
        self._visit_child(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if type(node.op) not in _UNARYOPS:
            raise ExpressionError(f"Unary operator {type(node.op).__name__} is not allowed")
        self._visit_child(node.operand)

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name):
            raise ExpressionError("Only simple function calls are allowed")
        fname = node.func.id
        if fname not in self.limits.allowed_functions:
            raise ExpressionError(
                f"Function '{fname}' is not in the allowed set",
                details={"function": fname},
            )
        for arg in node.args:
            self._visit_child(arg)
        for kw in node.keywords:
            self._visit_child(kw.value)

    def _visit_child(self, node: ast.AST) -> None:
        """Visit a child node, incrementing the effective depth."""
        # We re-use the public visit() which already checks depth; we just
        # bump a thread-local-like counter stored on the instance.
        prev = getattr(self, "_current_depth", 0)
        self._current_depth = prev + 1
        try:
            self.visit(node, depth=self._current_depth)
        finally:
            self._current_depth = prev

    def visit_Attribute(self, node: ast.Attribute) -> None:
        # Disallow attribute access entirely for safety
        raise ExpressionError("Attribute access is not allowed in expressions")

    def visit_Subscript(self, node: ast.Subscript) -> None:
        raise ExpressionError("Subscripting is not allowed in expressions")

    def visit_List(self, node: ast.List) -> None:
        # Allow lists for matrix construction / multi-arg helpers
        for elt in node.elts:
            self._visit_child(elt)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            self._visit_child(elt)

    # --- Explicitly forbidden ---

    def visit_Import(self, node: ast.Import) -> None:
        raise ExpressionError("Import statements are forbidden")

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        raise ExpressionError("Import statements are forbidden")

    def visit_Lambda(self, node: ast.Lambda) -> None:
        raise ExpressionError("Lambda expressions are forbidden")

    def visit_ListComp(self, node: ast.ListComp) -> None:
        raise ExpressionError("Comprehensions are forbidden")

    def visit_DictComp(self, node: ast.DictComp) -> None:
        raise ExpressionError("Comprehensions are forbidden")

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        raise ExpressionError("Generator expressions are forbidden")

    def visit_IfExp(self, node: ast.IfExp) -> None:
        raise ExpressionError("Conditional expressions are forbidden")

    def visit_Compare(self, node: ast.Compare) -> None:
        # Comparisons are useful for equations / inequalities; allow a restricted set
        allowed = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE)
        for op in node.ops:
            if type(op) not in allowed:
                raise ExpressionError(f"Comparison operator {type(op).__name__} is not allowed")
        self._visit_child(node.left)
        for comp in node.comparators:
            self._visit_child(comp)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        raise ExpressionError("Boolean operators are forbidden")

    def visit_JoinedStr(self, node: ast.JoinedStr) -> None:
        raise ExpressionError("f-strings are forbidden")


class SafeEvaluator:
    """
    Parse and convert a mathematical expression string into a SymPy object
    without using eval() or exec().

    Example:
        evaluator = SafeEvaluator()
        expr = evaluator.parse("sin(x)**2 + cos(x)**2")
        # expr is a sympy expression
    """

    def __init__(self, limits: ExpressionLimits | None = None) -> None:
        self.limits = limits or ExpressionLimits()
        # Pre-build a safe local namespace of sympy functions / constants
        self._namespace: dict[str, Any] = {
            # Constants
            "pi": sp.pi,
            "E": sp.E,
            "I": sp.I,
            "oo": sp.oo,
            "zoo": sp.zoo,
            "nan": sp.nan,
            # Core constructors
            "Symbol": sp.Symbol,
            "symbols": sp.symbols,
            "Integer": sp.Integer,
            "Rational": sp.Rational,
            "Float": sp.Float,
            "Matrix": sp.Matrix,
            "eye": sp.eye,
            "zeros": sp.zeros,
            "ones": sp.ones,
            "diag": sp.diag,
            # Elementary
            "Abs": sp.Abs,
            "abs": sp.Abs,
            "sign": sp.sign,
            "sqrt": sp.sqrt,
            "cbrt": sp.cbrt,
            "root": sp.root,
            "exp": sp.exp,
            "log": sp.log,
            "ln": sp.log,
            "log10": lambda x: sp.log(x, 10),
            "log2": lambda x: sp.log(x, 2),
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "asin": sp.asin,
            "acos": sp.acos,
            "atan": sp.atan,
            "atan2": sp.atan2,
            "sinh": sp.sinh,
            "cosh": sp.cosh,
            "tanh": sp.tanh,
            "asinh": sp.asinh,
            "acosh": sp.acosh,
            "atanh": sp.atanh,
            "sec": sp.sec,
            "csc": sp.csc,
            "cot": sp.cot,
            "floor": sp.floor,
            "ceiling": sp.ceiling,
            "ceil": sp.ceiling,
            "frac": sp.frac,
            "Mod": sp.Mod,
            "mod": sp.Mod,
            "factorial": sp.factorial,
            "binomial": sp.binomial,
            "gcd": sp.gcd,
            "lcm": sp.lcm,
            "Min": sp.Min,
            "Max": sp.Max,
            "min": sp.Min,
            "max": sp.Max,
            "re": sp.re,
            "im": sp.im,
            "conjugate": sp.conjugate,
            "arg": sp.arg,
            "Heaviside": sp.Heaviside,
            "DiracDelta": sp.DiracDelta,
            # Calculus (returned as unevaluated or applied later)
            "diff": sp.diff,
            "Derivative": sp.Derivative,
            "Integral": sp.Integral,
            "integrate": sp.integrate,
            "Sum": sp.Sum,
            "Product": sp.Product,
            "limit": sp.limit,
            "Limit": sp.Limit,
            "trace": sp.trace,
            "Transpose": sp.Transpose,
            "adjoint": sp.adjoint,
            "Determinant": sp.Determinant,
        }

    def validate(self, expression: str) -> None:
        """
        Validate that *expression* is syntactically safe and within complexity limits.
        Raises ExpressionError or ComplexityLimitError on failure.
        """
        if not isinstance(expression, str):
            raise ExpressionError("Expression must be a string")
        if len(expression) > self.limits.max_string_length:
            raise ComplexityLimitError(
                f"Expression string exceeds maximum length ({self.limits.max_string_length})"
            )
        if not expression.strip():
            raise ExpressionError("Expression is empty")

        try:
            tree = ast.parse(expression, mode="eval")
        except SyntaxError as exc:
            raise ExpressionError(f"Syntax error in expression: {exc}") from exc

        visitor = _SafeNodeVisitor(self.limits)
        visitor.visit(tree)

    def parse(self, expression: str, symbols: dict[str, sp.Symbol] | None = None) -> sp.Expr:
        """
        Parse *expression* into a SymPy expression.

        Parameters
        ----------
        expression:
            Mathematical expression as a string (e.g. ``"sin(x)**2 + y"``).
        symbols:
            Optional pre-created symbol map. Unknown names are created as real symbols.

        Returns
        -------
        sympy.Expr
        """
        self.validate(expression)

        # Build a local namespace that includes user symbols
        local_ns: dict[str, Any] = dict(self._namespace)
        if symbols:
            local_ns.update(symbols)

        # Use sympy's own parser which is safer than eval, but we already validated AST
        # We still avoid sympy.sympify with evaluate=True on untrusted input for extra safety;
        # instead we use a controlled approach.
        try:
            # sympy.parsing.sympy_parser is more controlled
            from sympy.parsing.sympy_parser import (
                parse_expr,
                standard_transformations,
                implicit_multiplication_application,
            )
            transformations = standard_transformations + (implicit_multiplication_application,)
            expr = parse_expr(
                expression,
                local_dict=local_ns,
                transformations=transformations,
                evaluate=False,
            )
        except Exception as exc:
            raise ExpressionError(f"Failed to parse expression: {exc}") from exc

        return expr

    def parse_equation(
        self, expression: str, symbols: dict[str, sp.Symbol] | None = None
    ) -> sp.Equality | sp.Expr:
        """Parse an expression that may contain a relational operator."""
        self.validate(expression)
        local_ns: dict[str, Any] = dict(self._namespace)
        if symbols:
            local_ns.update(symbols)
        try:
            from sympy.parsing.sympy_parser import (
                parse_expr,
                standard_transformations,
                implicit_multiplication_application,
            )
            transformations = standard_transformations + (implicit_multiplication_application,)
            expr = parse_expr(
                expression,
                local_dict=local_ns,
                transformations=transformations,
                evaluate=False,
            )
        except Exception as exc:
            raise ExpressionError(f"Failed to parse equation: {exc}") from exc
        return expr


def check_matrix_dims(rows: int, cols: int, max_dim: int = 64) -> None:
    """Raise DimensionLimitError if matrix dimensions are too large."""
    from ae.mot.core.errors import DimensionLimitError

    if rows > max_dim or cols > max_dim:
        raise DimensionLimitError(
            f"Matrix dimensions ({rows}×{cols}) exceed limit ({max_dim})",
            details={"rows": rows, "cols": cols, "max": max_dim},
        )
    if rows < 0 or cols < 0:
        raise DimensionLimitError("Matrix dimensions must be non-negative")