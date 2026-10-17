"""AST policy checks, ruff integration and the subprocess sandbox."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from m07_agent_patterns.codegen.models import Severity
from m07_agent_patterns.codegen.sandbox import NetworkIsolation, SandboxLimits, SandboxResult, SubprocessSandbox
from m07_agent_patterns.codegen.static_checks import analyze_source, find_ruff, parse_signature, run_ruff

CLEAN = '''\
"""Doc."""

from collections import deque

LIMIT = 10


def f(xs: list[int], k: int) -> int:
    """Return something."""
    window: deque[int] = deque(xs[:k])
    return len(window)
'''


def codes(findings: list) -> set[str]:
    return {f.code for f in findings}


def test_clean_module_has_no_findings() -> None:
    ok, findings = analyze_source(
        CLEAN, required_functions=["f"], planned_signatures={"f": "def f(xs: list[int], k: int) -> int"}
    )
    assert ok
    assert findings == []


def test_syntax_error_is_reported_without_execution() -> None:
    ok, findings = analyze_source("def f(:\n    pass\n")
    assert not ok
    assert findings[0].code == "AST001" and findings[0].severity is Severity.ERROR


@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("import os\n", "AST010"),
        ("from subprocess import run\n", "AST010"),
        ("import socket as s\n", "AST010"),
        ("from . import x\n", "AST010"),
        ("x = eval('1')\n", "AST011"),
        ("open('/etc/passwd')\n", "AST011"),
        ("y = ().__class__.__mro__\n", "AST012"),
    ],
)
def test_policy_violations_are_blocking(source: str, code: str) -> None:
    _, findings = analyze_source(source)
    blocking = [f for f in findings if f.severity is Severity.ERROR]
    assert code in codes(blocking)


def test_missing_required_function_and_arity_mismatch() -> None:
    source = "def g(a: int) -> int:\n    return a\n"
    _, findings = analyze_source(
        source,
        required_functions=["f", "g"],
        planned_signatures={"g": "def g(a: int, b: int) -> int"},
    )
    assert {"AST020", "AST021"} <= codes(findings)


def test_quality_warnings_do_not_block() -> None:
    source = (
        "print('side effect')\n"
        "def f(x, items=[]):\n"
        "    try:\n"
        "        while True:\n"
        "            x += 1\n"
        "    except:\n"
        "        pass\n"
    )
    _, findings = analyze_source(source)
    assert {"AST030", "AST040", "AST050", "AST051", "AST060", "AST070"} <= codes(findings)
    assert all(f.severity is Severity.WARNING for f in findings)


def test_parse_signature_handles_trailing_colon_and_garbage() -> None:
    node = parse_signature("def f(a: int, b: int) -> int:")
    assert node is not None and [a.arg for a in node.args.args] == ["a", "b"]
    assert parse_signature("not a signature") is None


@pytest.mark.skipif(find_ruff() is None, reason="ruff not installed")
def test_ruff_flags_undefined_name_as_error() -> None:
    findings = run_ruff("def f() -> int:\n    return missing_name\n", ruff_path=find_ruff() or "ruff")
    assert any(f.code == "F821" and f.severity is Severity.ERROR for f in findings)


def test_ruff_missing_binary_degrades_gracefully() -> None:
    assert run_ruff("x = 1\n", ruff_path="/nonexistent/ruff") == []


# ----------------------------------------------------------------- sandbox
def _run(tmp_path: Path, code: str, **limits: float) -> SandboxResult:
    script = tmp_path / "probe.py"
    script.write_text(code, encoding="utf-8")
    sandbox = SubprocessSandbox(SandboxLimits(**limits) if limits else None, network=NetworkIsolation.GUARD_ONLY)
    return sandbox.run_python(tmp_path, ["probe.py"])


def test_sandbox_captures_output_and_exit_code(tmp_path: Path) -> None:
    result = _run(tmp_path, "import sys\nprint('hi')\nsys.exit(3)\n")
    assert result.returncode == 3 and result.stdout.strip() == "hi" and not result.timed_out


def test_sandbox_kills_infinite_loop_on_timeout(tmp_path: Path) -> None:
    result = _run(tmp_path, "while True:\n    pass\n", timeout_s=1.0)
    assert result.timed_out and result.returncode is None
    assert result.duration_s < 10


def test_sandbox_blocks_network_even_without_namespace(tmp_path: Path) -> None:
    code = (
        "import socket\n"
        "try:\n"
        "    socket.create_connection(('example.com', 80), timeout=2)\n"
        "except OSError as exc:\n"
        "    print('blocked:', exc)\n"
    )
    result = _run(tmp_path, code)
    assert "blocked: network access is disabled" in result.stdout


def test_sandbox_scrubs_secrets_from_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")
    result = _run(tmp_path, "import os\nprint(os.environ.get('ANTHROPIC_API_KEY', 'absent'))\n")
    assert result.stdout.strip() == "absent"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS semantics are Linux-specific")
def test_sandbox_enforces_memory_limit(tmp_path: Path) -> None:
    code = "try:\n    b = bytearray(800 * 1024 * 1024)\n    print('allocated')\nexcept MemoryError:\n    print('memory-limited')\n"
    result = _run(tmp_path, code, memory_bytes=256 * 1024 * 1024)
    assert "memory-limited" in result.stdout
