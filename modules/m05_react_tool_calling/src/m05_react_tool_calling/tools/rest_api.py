"""An in-process mock inventory REST API plus a typed client for it.

``httpx.MockTransport`` routes requests to a Python handler, so the client code
is byte-for-byte the code you would point at a real service (``base_url``,
status-code handling, ``Retry-After``), yet tests run with no sockets at all.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError

from ..errors import ApiError
from ..logging_setup import log_event

logger = logging.getLogger("m05.rest_api")

_SKU_RE = re.compile(r"^SKU-\d{4}$")
_ORDER_RE = re.compile(r"^ORD-\d{4}$")


class Product(BaseModel):
    model_config = ConfigDict(frozen=True)

    sku: str
    name: str
    category: str
    unit_price: float
    currency: str = "USD"
    stock: int


class OrderLine(BaseModel):
    sku: str
    quantity: int


class Order(BaseModel):
    order_id: str
    status: str
    lines: list[OrderLine]


DEFAULT_PRODUCTS: tuple[Product, ...] = (
    Product(sku="SKU-1001", name="Ergonomic Keyboard", category="peripherals", unit_price=89.00, stock=42),
    Product(sku="SKU-1002", name="27in 4K Monitor", category="displays", unit_price=329.99, stock=7),
    Product(sku="SKU-1003", name="USB-C Dock", category="peripherals", unit_price=149.50, stock=0),
)
DEFAULT_ORDERS: tuple[Order, ...] = (
    Order(
        order_id="ORD-5001",
        status="shipped",
        lines=[OrderLine(sku="SKU-1001", quantity=3), OrderLine(sku="SKU-1002", quantity=1)],
    ),
)


@dataclass
class MockInventoryService:
    """Server-side state and routing. ``fail_next`` injects HTTP failures for tests."""

    products: dict[str, Product] = field(default_factory=lambda: {p.sku: p for p in DEFAULT_PRODUCTS})
    orders: dict[str, Order] = field(default_factory=lambda: {o.order_id: o for o in DEFAULT_ORDERS})
    fail_next: list[int] = field(default_factory=list)
    request_log: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def handle(self, request: httpx.Request) -> httpx.Response:
        with self._lock:
            self.request_log.append(f"{request.method} {request.url.path}")
            injected = self.fail_next.pop(0) if self.fail_next else None
        if injected is not None:
            headers = {"Retry-After": "0"} if injected in (429, 503) else {}
            return httpx.Response(injected, json={"error": f"injected failure {injected}"}, headers=headers)
        if request.method != "GET":
            return httpx.Response(405, json={"error": "method not allowed"})
        path = request.url.path
        if match := re.fullmatch(r"/v1/products/([^/]+)", path):
            sku = match.group(1)
            if not _SKU_RE.match(sku):
                return httpx.Response(400, json={"error": f"malformed SKU {sku!r}; expected format SKU-0000"})
            product = self.products.get(sku)
            if product is None:
                return httpx.Response(404, json={"error": f"product {sku} not found"})
            return httpx.Response(200, json=product.model_dump())
        if path == "/v1/products":
            category = request.url.params.get("category")
            items = [p.model_dump() for p in self.products.values() if category in (None, p.category)]
            return httpx.Response(200, json={"items": items})
        if match := re.fullmatch(r"/v1/orders/([^/]+)", path):
            order_id = match.group(1)
            if not _ORDER_RE.match(order_id):
                return httpx.Response(400, json={"error": f"malformed order id {order_id!r}; expected ORD-0000"})
            order = self.orders.get(order_id)
            if order is None:
                return httpx.Response(404, json={"error": f"order {order_id} not found"})
            return httpx.Response(200, json=order.model_dump())
        return httpx.Response(404, json={"error": f"no route for {path}"})

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)


class InventoryApiClient:
    """Typed client with bounded retries on 429/503 that honours ``Retry-After``."""

    def __init__(
        self,
        http: httpx.Client,
        *,
        max_retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = http
        self._max_retries = max_retries
        self._sleep = sleep

    @classmethod
    def with_mock(cls, service: MockInventoryService | None = None, **kwargs: object) -> InventoryApiClient:
        svc = service or MockInventoryService()
        http = httpx.Client(transport=svc.transport(), base_url="https://inventory.internal", timeout=5.0)
        return cls(http, **kwargs)  # type: ignore[arg-type]

    def _get(self, path: str, params: dict[str, str] | None = None) -> object:
        attempt = 0
        while True:
            try:
                response = self._http.get(path, params=params)
            except httpx.HTTPError as exc:
                raise ApiError(0, f"transport error: {exc}") from exc
            if response.status_code in (429, 503) and attempt < self._max_retries:
                delay = float(response.headers.get("Retry-After", "1") or 1)
                log_event(logger, "api_retry", logging.WARNING, path=path, status=response.status_code, delay_s=delay)
                self._sleep(min(delay, 10.0))
                attempt += 1
                continue
            if response.is_success:
                try:
                    return response.json()
                except json.JSONDecodeError as exc:
                    raise ApiError(response.status_code, "response body is not JSON") from exc
            try:
                message = str(response.json().get("error", response.text))
            except (json.JSONDecodeError, AttributeError):
                message = response.text[:200]
            raise ApiError(response.status_code, message)

    def get_product(self, sku: str) -> Product:
        return self._parse(Product, self._get(f"/v1/products/{sku}"))

    def list_products(self, category: str | None = None) -> list[Product]:
        data = self._get("/v1/products", params={"category": category} if category else None)
        items = data.get("items", []) if isinstance(data, dict) else []
        return [self._parse(Product, item) for item in items]

    def get_order(self, order_id: str) -> Order:
        return self._parse(Order, self._get(f"/v1/orders/{order_id}"))

    @staticmethod
    def _parse[M: BaseModel](model: type[M], data: object) -> M:
        try:
            return model.model_validate(data)
        except ValidationError as exc:
            detail = f"upstream returned an unexpected payload: {exc.error_count()} validation errors"
            raise ApiError(502, detail) from exc

    def close(self) -> None:
        self._http.close()
