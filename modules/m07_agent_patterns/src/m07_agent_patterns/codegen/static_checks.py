"""Static analysis of generated code: AST policy checks plus optional ruff.

Parsing source with :func:`ast.parse` never executes it, so everything in this
file is safe to run in-process. Anything that *executes* generated code lives
in :mod:`m07_agent_patterns.codegen.sandbox`.
"""

from __future__ import annotations

import ast
import json
import logging
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from .models import Severity, StaticFinding

logger = logging.getLogger(__name__)

DEFAULT_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {
        "__future__",
        "abc",
        "bisect",
        "collections",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
    }
)
FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "input", "breakpoint", "globals", "locals", "vars"}
)
FORBIDDEN_ATTRIBUTES: frozenset[str] = frozenset(
    {"__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__", "__mro__", "__bases__"}
)
RUFF_ERROR_PREFIXES: tuple[str, ...] = ("E9", "F821", "F822", "F823", "F811")


def _finding(code: str, message: str, line: int | None, severity: Severity) -> StaticFinding:
    return StaticFinding(source="ast", code=code, message=message, line=line, severity=severity)


def _positional_params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
    return [a.arg for a in (*fn.args.posonlyargs, *fn.args.args)]


def parse_signature(signature: str) -> ast.FunctionDef | None:
    """Turn a planner signature string into an AST node (``None`` if unparsable)."""
    try:
        module = ast.parse(signature.rstrip().rstrip(":") + ":\n    ...\n")
    except SyntaxError:
        return None
    node = module.body[0] if module.body else None
    return node if isinstance(node, ast.FunctionDef) else None


class _PolicyVisitor(ast.NodeVisitor):
    def __init__(self, allowed_imports: frozenset[str]) -> None:
        self.allowed_imports = allowed_imports
        self.findings: list[StaticFinding] = []

    # -- imports ---------------------------------------------------------
    def _check_module(self, module: str, line: int) -> None:
        root = module.split(".")[0]
        if root not in self.allowed_imports:
            self.findings.append(
                _finding("AST010", f"import of '{module}' is not on the allowlist", line, Severity.ERROR)
            )

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._check_module(alias.name, node.lineno)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            self.findings.append(_finding("AST010", "relative imports are not allowed", node.lineno, Severity.ERROR))
        elif node.module:
            self._check_module(node.module, node.lineno)
        self.generic_visit(node)

    # -- dangerous calls / attributes -------------------------------------
    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
            self.findings.append(
                _finding("AST011", f"call to forbidden builtin '{node.func.id}()'", node.lineno, Severity.ERROR)
            )
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in FORBIDDEN_ATTRIBUTES:
            self.findings.append(
                _finding("AST012", f"access to introspection attribute '{node.attr}'", node.lineno, Severity.ERROR)
            )
        self.generic_visit(node)

    # -- quality signals ---------------------------------------------------
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is None:
            self.findings.append(
                _finding("AST040", "bare 'except:' swallows every error", node.lineno, Severity.WARNING)
            )
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        is_constant_true = isinstance(node.test, ast.Constant) and node.test.value is True
        has_exit = any(isinstance(n, (ast.Break, ast.Return, ast.Raise)) for n in ast.walk(node))
        if is_constant_true and not has_exit:
            self.findings.append(
                _finding("AST060", "'while True' loop without break/return/raise", node.lineno, Severity.WARNING)
            )
        self.generic_visit(node)

    def _check_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.returns is None:
            self.findings.append(
                _finding("AST050", f"function '{node.name}' has no return annotation", node.lineno, Severity.WARNING)
            )
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
            if arg.annotation is None and arg.arg not in {"self", "cls"}:
                self.findings.append(
                    _finding(
                        "AST051",
                        f"parameter '{arg.arg}' of '{node.name}' is unannotated",
                        node.lineno,
                        Severity.WARNING,
                    )
                )
        for default in (*node.args.defaults, *node.args.kw_defaults):
            if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                self.findings.append(
                    _finding("AST070", f"mutable default argument in '{node.name}'", node.lineno, Severity.WARNING)
                )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._check_function(node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._check_function(node)
        self.generic_visit(node)


_SAFE_TOPLEVEL = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _is_main_guard(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.If)
        and isinstance(node.test, ast.Compare)
        and isinstance(node.test.left, ast.Name)
        and node.test.left.id == "__name__"
    )


def _toplevel_side_effects(tree: ast.Module) -> list[StaticFinding]:
    findings: list[StaticFinding] = []
    for index, node in enumerate(tree.body):
        if isinstance(node, _SAFE_TOPLEVEL) or _is_main_guard(node):
            continue
        if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue  # module docstring
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and not any(isinstance(n, ast.Call) for n in ast.walk(node)):
            continue  # constant definitions
        findings.append(
            _finding("AST030", "top-level statement executes at import time", node.lineno, Severity.WARNING)
        )
    return findings


def analyze_source(
    source: str,
    *,
    required_functions: Iterable[str] = (),
    planned_signatures: Mapping[str, str] | None = None,
    allowed_imports: frozenset[str] = DEFAULT_ALLOWED_IMPORTS,
) -> tuple[bool, list[StaticFinding]]:
    """Return ``(syntax_ok, findings)`` for ``source`` without executing it."""
    try:
        tree = ast.parse(source, filename="solution.py")
    except SyntaxError as exc:
        return False, [_finding("AST001", f"SyntaxError: {exc.msg}", exc.lineno, Severity.ERROR)]

    visitor = _PolicyVisitor(allowed_imports)
    visitor.visit(tree)
    findings = visitor.findings + _toplevel_side_effects(tree)

    defined = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for name in required_functions:
        if name not in defined:
            findings.append(
                _finding("AST020", f"required top-level function '{name}' is missing", None, Severity.ERROR)
            )

    for name, signature in (planned_signatures or {}).items():
        planned = parse_signature(signature)
        actual = defined.get(name)
        if planned is None or actual is None:
            continue
        expected_params, actual_params = _positional_params(planned), _positional_params(actual)
        if len(expected_params) != len(actual_params):
            findings.append(
                _finding(
                    "AST021",
                    f"'{name}' takes {len(actual_params)} positional params {actual_params}, "
                    f"plan specifies {len(expected_params)} {expected_params}",
                    actual.lineno,
                    Severity.ERROR,
                )
            )
    findings.sort(key=lambda f: (f.line or 0, f.code))
    return True, findings


def find_ruff() -> str | None:
    return shutil.which("ruff")


def run_ruff(source: str, *, ruff_path: str, timeout_s: float = 15.0) -> list[StaticFinding]:
    """Lint ``source`` with ruff. Ruff reads files but never imports or runs them."""
    with tempfile.TemporaryDirectory(prefix="m07-ruff-") as tmp:
        target = Path(tmp) / "solution.py"
        target.write_text(source, encoding="utf-8")
        argv = [
            ruff_path,
            "check",
            "--isolated",
            "--no-cache",
            "--output-format",
            "json",
            "--select",
            "E9,F,B",
            str(target),
        ]
        try:
            completed = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("ruff could not run (%s); continuing with AST checks only", exc)
            return []
    if completed.returncode not in (0, 1):
        logger.warning("ruff exited %s: %s", completed.returncode, completed.stderr.strip()[:300])
        return []
    try:
        raw = json.loads(completed.stdout or "[]")
    except json.JSONDecodeError:
        logger.warning("ruff produced non-JSON output; ignoring")
        return []
    findings: list[StaticFinding] = []
    for item in raw:
        code = str(item.get("code") or "ruff")
        severity = Severity.ERROR if code.startswith(RUFF_ERROR_PREFIXES) else Severity.WARNING
        location = item.get("location") or {}
        findings.append(
            StaticFinding(
                source="ruff",
                code=code,
                message=str(item.get("message", "")),
                line=location.get("row"),
                severity=severity,
            )
        )
    return findings
