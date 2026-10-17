"""The three lab tool systems: math sandbox, confined filesystem reader, mock REST API."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from m05_react_tool_calling import ToolRegistry
from m05_react_tool_calling.errors import ApiError, MathSandboxError, SandboxViolationError, ToolError
from m05_react_tool_calling.tools import (
    InventoryApiClient,
    MockInventoryService,
    SafeMathEvaluator,
    SandboxedFileReader,
)


# ============================================================================ math sandbox
@pytest.mark.parametrize(
    "expr, expected",
    [
        ("1 + 2 * 3", 7),
        ("(3 * 89.00 + 2 * 329.99) * 1.0825", pytest.approx(1003.45585)),
        ("2 ** 10", 1024),
        ("-(4 - 6) // 3", 0),
        ("17 % 5", 2),
        ("sqrt(16) + abs(-2)", 6.0),
        ("round(pi, 2)", 3.14),
        ("max(1, 9, 3) - min(4, 2)", 7),
        ("factorial(5)", 120),
        ("log10(1000)", pytest.approx(3.0)),
    ],
)
def test_math_evaluates(expr: str, expected: object) -> None:
    assert SafeMathEvaluator().evaluate(expr) == expected


@pytest.mark.parametrize(
    "expr, fragment",
    [
        ("__import__('os').system('id')", "only these functions"),
        ("().__class__.__mro__", "unsupported syntax: Attribute"),
        ("open('/etc/passwd')", "only these functions"),
        ("x + 1", "unknown name 'x'"),
        ("lambda: 1", "unsupported syntax: Lambda"),
        ("[i for i in range(9)]", "unsupported syntax: ListComp"),
        ("'a' * 3", "unsupported literal str"),
        ("True + 1", "booleans"),
        ("1 / 0", "division by zero"),
        ("9 ** 9999", "exponent"),
        ("(10 ** 999) ** 2", "exceeds 4096 bits"),
        ("factorial(10000)", "between 0 and 500"),
        ("sqrt(-1)", "math error"),
        ("1 +", "invalid syntax"),
        ("", "empty"),
        ("sqrt(x=4)", "only these functions"),
        ("1 if 1 else 2", "unsupported syntax: IfExp"),
    ],
)
def test_math_rejects(expr: str, fragment: str) -> None:
    with pytest.raises(MathSandboxError, match=fragment.replace("(", r"\(")):
        SafeMathEvaluator().evaluate(expr)


def test_math_limits_length_and_complexity() -> None:
    with pytest.raises(MathSandboxError, match="longer than"):
        SafeMathEvaluator(max_length=10).evaluate("1+1+1+1+1+1+1")
    with pytest.raises(MathSandboxError, match="too complex"):
        SafeMathEvaluator(max_nodes=5).evaluate("1+2+3+4+5")


# ============================================================================ filesystem
def test_fs_reads_inside_root(sandbox: Path) -> None:
    reader = SandboxedFileReader(sandbox)
    content = reader.read_text("notes/request.md")
    assert content.path == "notes/request.md"
    assert "SKU-1001" in content.content and not content.truncated
    listing = reader.list_dir(".")
    assert [(e.name, e.kind) for e in listing.entries] == [("notes", "dir"), ("policy.txt", "file")]


@pytest.mark.parametrize("bad", ["../secret.txt", "notes/../../secret.txt", "/etc/passwd", "a\x00b", "  "])
def test_fs_rejects_traversal_and_absolute(sandbox: Path, bad: str) -> None:
    (sandbox.parent / "secret.txt").write_text("top secret", encoding="utf-8")
    with pytest.raises(SandboxViolationError):
        SandboxedFileReader(sandbox).read_text(bad)


def test_fs_rejects_symlink_escape(sandbox: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("should never be read", encoding="utf-8")
    os.symlink(outside, sandbox / "notes" / "link.txt")
    os.symlink(tmp_path, sandbox / "escape_dir")
    reader = SandboxedFileReader(sandbox)
    with pytest.raises(SandboxViolationError, match="escapes the sandbox"):
        reader.read_text("notes/link.txt")
    with pytest.raises(SandboxViolationError, match="escapes the sandbox"):
        reader.read_text("escape_dir/outside.txt")
    names = [e.name for e in reader.list_dir("notes").entries]
    assert "link.txt" not in names  # escaping links are not even advertised


def test_fs_allows_symlink_within_root(sandbox: Path) -> None:
    os.symlink(sandbox / "policy.txt", sandbox / "notes" / "policy_link.txt")
    assert "8.25%" in SandboxedFileReader(sandbox).read_text("notes/policy_link.txt").content


def test_fs_other_failures(sandbox: Path) -> None:
    (sandbox / "blob.txt").write_bytes(b"abc\x00def")
    (sandbox / "big.txt").write_text("y" * 100, encoding="utf-8")
    (sandbox / "script.py").write_text("print(1)", encoding="utf-8")
    reader = SandboxedFileReader(sandbox, max_bytes=10)
    with pytest.raises(ToolError, match="no such file"):
        reader.read_text("missing.txt")
    with pytest.raises(ToolError, match="binary"):
        reader.read_text("blob.txt")
    with pytest.raises(SandboxViolationError, match="not allowed"):
        reader.read_text("script.py")
    big = reader.read_text("big.txt")
    assert big.truncated and big.content == "y" * 10 and big.size_bytes == 100
    with pytest.raises(ToolError, match="not a directory"):
        reader.list_dir("policy.txt")


# ============================================================================ REST API
def test_api_client_happy_path(inventory: MockInventoryService) -> None:
    client = InventoryApiClient.with_mock(inventory)
    product = client.get_product("SKU-1002")
    assert (product.name, product.unit_price, product.stock) == ("27in 4K Monitor", 329.99, 7)
    assert [p.sku for p in client.list_products("peripherals")] == ["SKU-1001", "SKU-1003"]
    assert client.get_order("ORD-5001").lines[0].quantity == 3
    assert inventory.request_log[0] == "GET /v1/products/SKU-1002"


@pytest.mark.parametrize(
    "call, status",
    [
        (lambda c: c.get_product("SKU-9999"), 404),
        (lambda c: c.get_product("bogus"), 400),
        (lambda c: c.get_order("ORD-1"), 400),
    ],
)
def test_api_client_errors(inventory: MockInventoryService, call: object, status: int) -> None:
    client = InventoryApiClient.with_mock(inventory)
    with pytest.raises(ApiError) as info:
        call(client)  # type: ignore[operator]
    assert info.value.status_code == status


def test_api_client_retries_429_then_succeeds(inventory: MockInventoryService) -> None:
    sleeps: list[float] = []
    inventory.fail_next.extend([429, 503])
    client = InventoryApiClient.with_mock(inventory, sleep=sleeps.append, max_retries=2)
    assert client.get_product("SKU-1001").sku == "SKU-1001"
    assert sleeps == [0.0, 0.0]
    assert len(inventory.request_log) == 3


def test_api_client_gives_up_after_retries(inventory: MockInventoryService) -> None:
    inventory.fail_next.extend([429, 429, 429])
    client = InventoryApiClient.with_mock(inventory, sleep=lambda _s: None, max_retries=2)
    with pytest.raises(ApiError, match="HTTP 429"):
        client.get_product("SKU-1001")


# ============================================================================ toolkit wiring
def test_lab_registry_exposes_three_tool_systems(lab_registry: ToolRegistry) -> None:
    assert lab_registry.names == ["calculate", "get_order", "get_product", "list_directory", "read_file"]
    for spec in lab_registry.specs():
        assert spec["strict"] is True
        assert spec["input_schema"]["additionalProperties"] is False


def test_lab_registry_end_to_end(lab_registry: ToolRegistry) -> None:
    calc = lab_registry.invoke("calculate", {"expression": "2 * 21"})
    assert json.loads(calc.content)["result"] == 42
    read = lab_registry.invoke("read_file", {"path": "policy.txt"})
    assert "8.25%" in json.loads(read.content)["content"]
    escape = lab_registry.invoke("read_file", {"path": "../../etc/passwd"})
    assert escape.is_error and "SandboxViolationError" in escape.content
    bad_sku = lab_registry.invoke("get_product", {"sku": "1001"})
    assert bad_sku.error_kind == "invalid_arguments"  # rejected locally, API never called
    missing = lab_registry.invoke("get_product", {"sku": "SKU-9999"})
    assert missing.is_error and "HTTP 404" in missing.content
    injection = lab_registry.invoke("calculate", {"expression": "__import__('os')"})
    assert injection.is_error and "MathSandboxError" in injection.content
