"""Deterministic review gates used by the ReviewerAgent.

The reviewer is deliberately *not* an LLM judge.  Style rules, API stability and
"does the regression test go red->green" are mechanically checkable, so they are
checked mechanically; an LLM reviewer can be layered on top for judgement calls,
never instead of these gates.
"""

from __future__ import annotations

import ast
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from .models import ReviewFinding

logger = logging.getLogger(__name__)

MAX_LINE_LENGTH = 100


def style_findings(path: str, source: str, *, library_code: bool) -> list[ReviewFinding]:
    """STYLE.md rules E501/W191/W291/E722/T201 plus a syntax check."""
    findings: list[ReviewFinding] = []
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        return [ReviewFinding(rule="E999", severity="error", message=f"syntax error: {exc.msg}", path=path, line=exc.lineno)]
    for number, line in enumerate(source.splitlines(), start=1):
        if len(line) > MAX_LINE_LENGTH:
            findings.append(
                ReviewFinding(rule="E501", severity="error", message=f"line is {len(line)} > {MAX_LINE_LENGTH} chars", path=path, line=number)
            )
        if "\t" in line[: len(line) - len(line.lstrip())]:
            findings.append(ReviewFinding(rule="W191", severity="error", message="tab indentation", path=path, line=number))
        if line != line.rstrip():
            findings.append(ReviewFinding(rule="W291", severity="error", message="trailing whitespace", path=path, line=number))
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            findings.append(ReviewFinding(rule="E722", severity="error", message="bare except", path=path, line=node.lineno))
        if (
            library_code
            and isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "print"
        ):
            findings.append(ReviewFinding(rule="T201", severity="error", message="print() in library code", path=path, line=node.lineno))
    return findings


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    params = [a.arg for a in (*args.posonlyargs, *args.args)]
    if args.vararg:
        params.append("*" + args.vararg.arg)
    params += [a.arg for a in args.kwonlyargs]
    if args.kwarg:
        params.append("**" + args.kwarg.arg)
    return f"{node.name}({', '.join(params)})"


def public_signatures(source: str) -> dict[str, str]:
    """Top-level public functions (and public methods as ``Class.method``) -> signature."""
    tree = ast.parse(source)
    found: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            found[node.name] = _signature(node)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                    found[f"{node.name}.{item.name}"] = _signature(item)
    return found


def api_findings(path: str, original: str, patched: str) -> list[ReviewFinding]:
    """API001: a bug fix must not remove or change public signatures."""
    before, after = public_signatures(original), public_signatures(patched)
    findings: list[ReviewFinding] = []
    for name, signature in before.items():
        if name not in after:
            findings.append(ReviewFinding(rule="API001", severity="error", message=f"public function {name} was removed", path=path))
        elif after[name] != signature:
            findings.append(
                ReviewFinding(rule="API001", severity="error", message=f"signature changed: {signature} -> {after[name]}", path=path)
            )
    return findings


def collect_test_names(source: str) -> list[str]:
    tree = ast.parse(source)
    return [
        node.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
    ]


def check_test_contract(path: str, original: str, new_test_code: str, combined: str) -> list[ReviewFinding]:
    """TST001: existing tests unchanged and not shadowed; TST002: at least one new test."""
    findings: list[ReviewFinding] = []
    existing = collect_test_names(original) if original else []
    try:
        added = collect_test_names(new_test_code)
    except SyntaxError as exc:
        return [ReviewFinding(rule="E999", severity="error", message=f"test code syntax error: {exc.msg}", path=path)]
    if not added:
        findings.append(ReviewFinding(rule="TST002", severity="error", message="no new test_* function was added", path=path))
    for name in sorted(set(existing) & set(added)):
        findings.append(
            ReviewFinding(rule="TST001", severity="error", message=f"new code redefines existing test {name}", path=path)
        )
    combined_names = collect_test_names(combined)
    duplicates = sorted({n for n in combined_names if combined_names.count(n) > 1})
    for name in duplicates:
        if name not in existing or name not in added:
            findings.append(ReviewFinding(rule="TST001", severity="error", message=f"duplicate test name {name}", path=path))
    if original:
        before = {n: s for n, s in public_signatures(original).items() if n.startswith("test_")}
        after = {n: s for n, s in public_signatures(combined).items() if n.startswith("test_")}
        for name, signature in before.items():
            if after.get(name) != signature:
                findings.append(
                    ReviewFinding(rule="TST001", severity="error", message=f"existing test signature changed: {signature}", path=path)
                )
    return findings


@dataclass(frozen=True)
class SandboxRun:
    outcome: str  # "passed" | "failed" | "error" | "timeout"
    tail: str


def run_tests_in_sandbox(
    repo_root: Path,
    overrides: Mapping[str, str],
    *,
    test_selector: str | None = None,
    timeout_s: float = 60.0,
) -> SandboxRun:
    """Copy the repo to a temp dir, apply ``overrides`` (relative path -> content), run pytest.

    The real repository is never modified.  The child gets a minimal environment so the
    parent's ``PYTEST_ADDOPTS``/``PYTHONPATH`` cannot leak in.
    """
    with tempfile.TemporaryDirectory(prefix="m09-review-") as tmp:
        sandbox = Path(tmp) / "repo"
        shutil.copytree(repo_root, sandbox, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"))
        for rel, content in overrides.items():
            target = (sandbox / rel).resolve()
            if not target.is_relative_to(sandbox.resolve()):
                return SandboxRun(outcome="error", tail=f"refusing to write outside sandbox: {rel}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-p", "no:randomly"]
        if test_selector:
            cmd.append(test_selector)
        env = {k: v for k, v in os.environ.items() if k in {"PATH", "HOME", "LANG", "LC_ALL", "SYSTEMROOT", "TMPDIR"}}
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            proc = subprocess.run(cmd, cwd=sandbox, env=env, capture_output=True, text=True, timeout=timeout_s, check=False)
        except subprocess.TimeoutExpired:
            return SandboxRun(outcome="timeout", tail=f"pytest exceeded {timeout_s:.0f}s")
        lines = (proc.stdout + proc.stderr).strip().splitlines()
        tail = lines[-1] if lines else ""
        if proc.returncode == 0:
            return SandboxRun(outcome="passed", tail=tail)
        if proc.returncode == 1:
            return SandboxRun(outcome="failed", tail=tail)
        logger.warning("pytest exited %d: %s", proc.returncode, "\n".join(lines[-10:]))
        return SandboxRun(outcome="error", tail=tail)
