"""Wire the three lab tool systems into one ``ToolRegistry``.

Tools are defined as closures over their dependencies (sandbox root, API
client) so the registry holds no globals and every test can build an isolated
toolkit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from pydantic import Field

from ..registry import ToolRegistry
from .fs_reader import DirectoryListing, FileContent, SandboxedFileReader
from .math_sandbox import CalculationResult, SafeMathEvaluator
from .rest_api import InventoryApiClient, Order, Product


def build_lab_registry(
    sandbox_root: Path | str,
    *,
    api: InventoryApiClient | None = None,
    evaluator: SafeMathEvaluator | None = None,
    registry: ToolRegistry | None = None,
) -> ToolRegistry:
    reg = registry or ToolRegistry()
    reader = SandboxedFileReader(sandbox_root)
    client = api or InventoryApiClient.with_mock()
    engine = evaluator or SafeMathEvaluator()

    @reg.tool
    def calculate(expression: Annotated[str, Field(max_length=500)]) -> CalculationResult:
        """Evaluate an arithmetic expression exactly and return the numeric result.

        Supports + - * / // % **, parentheses, the constants pi, e, tau and the
        functions sqrt, log, log10, log2, exp, sin, cos, tan, abs, floor, ceil,
        round, min, max, factorial. Use it for every calculation instead of
        doing arithmetic in your head.

        Args:
            expression: The expression, e.g. "(3 * 89.00 + 2 * 329.99) * 1.0825".
        """
        return CalculationResult(expression=expression, result=engine.evaluate(expression))

    @reg.tool
    def list_directory(path: str = ".") -> DirectoryListing:
        """List files and sub-directories inside the read-only document sandbox.

        Args:
            path: Directory relative to the sandbox root. Use "." for the root.
        """
        return reader.list_dir(path)

    @reg.tool
    def read_file(path: str) -> FileContent:
        """Read a UTF-8 text file (.txt, .md, .json, .csv, .log, .yaml, .toml) from the sandbox.

        Args:
            path: File path relative to the sandbox root, e.g. "notes/purchase_request.md".
                Absolute paths and paths that leave the sandbox are rejected.
        """
        return reader.read_text(path)

    @reg.tool
    def get_product(sku: Annotated[str, Field(pattern=r"^SKU-\d{4}$")]) -> Product:
        """Fetch live catalogue data (name, unit price, currency, stock) for one product.

        Args:
            sku: Product identifier in the form SKU-0000, e.g. "SKU-1001".
        """
        return client.get_product(sku)

    @reg.tool
    def get_order(order_id: Annotated[str, Field(pattern=r"^ORD-\d{4}$")]) -> Order:
        """Fetch an order's status and line items from the inventory API.

        Args:
            order_id: Order identifier in the form ORD-0000.
        """
        return client.get_order(order_id)

    return reg
