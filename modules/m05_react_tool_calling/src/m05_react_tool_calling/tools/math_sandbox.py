"""AST-whitelisted arithmetic evaluator. No ``eval``, no ``exec``, no attribute access.

``eval(expr, {"__builtins__": {}})`` is NOT a sandbox: ``().__class__.__mro__``
walks to ``object.__subclasses__()`` and from there to ``os``. The only safe
approach is to parse into an AST and interpret a tiny, explicit subset of node
types ourselves, rejecting everything else *before* any evaluation happens.
"""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable
from typing import Final

from pydantic import BaseModel

from ..errors import MathSandboxError

Number = int | float

_BIN_OPS: Final[dict[type[ast.operator], Callable[[Number, Number], Number]]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: Final[dict[type[ast.unaryop], Callable[[Number], Number]]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_CONSTANTS: Final[dict[str, float]] = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _factorial(x: Number) -> int:
    if not float(x).is_integer() or x < 0 or x > 500:
        raise MathSandboxError("factorial() needs an integer between 0 and 500")
    return math.factorial(int(x))


def _round(x: Number, ndigits: Number = 0) -> Number:
    if not float(ndigits).is_integer() or not -20 <= ndigits <= 20:
        raise MathSandboxError("round() ndigits must be an integer in [-20, 20]")
    return round(x, int(ndigits))


_FUNCTIONS: Final[dict[str, Callable[..., Number]]] = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "round": _round,
    "min": min,
    "max": max,
    "factorial": _factorial,
}


class CalculationResult(BaseModel):
    expression: str
    result: Number


class SafeMathEvaluator:
    """Evaluate arithmetic with hard limits on size, depth and magnitude."""

    def __init__(
        self,
        *,
        max_length: int = 500,
        max_nodes: int = 200,
        max_exponent: int = 1_000,
        max_int_bits: int = 4_096,
    ) -> None:
        self.max_length = max_length
        self.max_nodes = max_nodes
        self.max_exponent = max_exponent
        self.max_int_bits = max_int_bits

    def evaluate(self, expression: str) -> Number:
        expr = expression.strip()
        if not expr:
            raise MathSandboxError("expression is empty")
        if len(expr) > self.max_length:
            raise MathSandboxError(f"expression longer than {self.max_length} characters")
        try:
            tree = ast.parse(expr, mode="eval")
        except SyntaxError as exc:
            raise MathSandboxError(f"invalid syntax at column {exc.offset}: {exc.msg}") from exc
        node_count = sum(1 for _ in ast.walk(tree))
        if node_count > self.max_nodes:
            raise MathSandboxError(f"expression too complex ({node_count} nodes > {self.max_nodes})")
        try:
            value = self._eval(tree.body)
        except MathSandboxError:
            raise
        except ZeroDivisionError as exc:
            raise MathSandboxError("division by zero") from exc
        except (ValueError, OverflowError, TypeError) as exc:
            raise MathSandboxError(f"math error: {exc}") from exc
        if isinstance(value, float) and not math.isfinite(value):
            raise MathSandboxError("result is not a finite number")
        return value

    def _check(self, value: Number) -> Number:
        if isinstance(value, int) and value.bit_length() > self.max_int_bits:
            raise MathSandboxError(f"integer result exceeds {self.max_int_bits} bits")
        return value

    def _eval(self, node: ast.AST) -> Number:
        match node:
            case ast.Constant(value=bool()):
                raise MathSandboxError("booleans are not numbers here")
            case ast.Constant(value=int() | float() as value):
                return value
            case ast.Constant(value=other):
                raise MathSandboxError(f"unsupported literal {type(other).__name__}")
            case ast.Name(id=name):
                if name in _CONSTANTS:
                    return _CONSTANTS[name]
                raise MathSandboxError(f"unknown name {name!r}; allowed constants: {', '.join(_CONSTANTS)}")
            case ast.UnaryOp(op=op, operand=operand) if type(op) in _UNARY_OPS:
                return _UNARY_OPS[type(op)](self._eval(operand))
            case ast.BinOp(left=left, op=op, right=right) if type(op) in _BIN_OPS:
                lhs, rhs = self._eval(left), self._eval(right)
                if isinstance(op, ast.Pow) and abs(rhs) > self.max_exponent:
                    raise MathSandboxError(f"exponent {rhs} exceeds limit {self.max_exponent}")
                return self._check(_BIN_OPS[type(op)](lhs, rhs))
            case ast.Call(func=ast.Name(id=fname), args=args, keywords=[]) if fname in _FUNCTIONS:
                if not args:
                    raise MathSandboxError(f"{fname}() needs at least one argument")
                return self._check(_FUNCTIONS[fname](*(self._eval(a) for a in args)))
            case ast.Call():
                raise MathSandboxError(f"only these functions are allowed: {', '.join(sorted(_FUNCTIONS))}")
            case _:
                raise MathSandboxError(f"unsupported syntax: {type(node).__name__}")


def calculate(expression: str, evaluator: SafeMathEvaluator | None = None) -> CalculationResult:
    """Convenience wrapper used by the tool layer."""
    engine = evaluator or SafeMathEvaluator()
    return CalculationResult(expression=expression, result=engine.evaluate(expression))
