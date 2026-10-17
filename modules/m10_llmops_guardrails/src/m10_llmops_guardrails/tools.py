"""Least-privilege tool registry with schema validation and human-approval gates.

The registry is the *last* line of defence against prompt injection: even if a
malicious instruction slips past every text filter and the model obeys it, the call
still has to pass (1) the per-agent allowlist, (2) Pydantic argument validation, and
(3) the approval policy for privileged (write / side-effecting) tools.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import ToolApprovalRequiredError, ToolArgumentError, ToolNotPermittedError
from .llm import ToolCall, ToolSpec

logger = logging.getLogger(__name__)

Privilege = Literal["read", "write"]


class ToolDefinition(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], str]
    privilege: Privilege = "read"
    requires_approval: bool = False

    def spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, input_schema=self.args_model.model_json_schema())


class ToolResult(BaseModel):
    call_id: str
    name: str
    status: Literal["ok", "error", "denied", "approval_required", "invalid_args"]
    content: str


class ApprovalPolicy(Protocol):
    """Decides whether a privileged call may run (e.g. a human clicked "approve")."""

    def approve(self, call: ToolCall, definition: ToolDefinition) -> bool: ...


class DenyAllApprovals:
    """Default: privileged calls are never auto-approved."""

    def approve(self, call: ToolCall, definition: ToolDefinition) -> bool:
        logger.info("approval denied for %s (no human approver configured)", call.name)
        return False


class AutoApproveAll:
    """INSECURE: approves everything. Used only to model the unguarded baseline."""

    def approve(self, call: ToolCall, definition: ToolDefinition) -> bool:
        return True


class ToolRegistry:
    def __init__(self, tools: list[ToolDefinition], *, approval_policy: ApprovalPolicy | None = None) -> None:
        self._tools = {t.name: t for t in tools}
        if len(self._tools) != len(tools):
            raise ValueError("duplicate tool names")
        self.approval_policy: ApprovalPolicy = approval_policy or DenyAllApprovals()

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def restricted(self, allowed: set[str] | frozenset[str], *, approval_policy: ApprovalPolicy | None = None) -> ToolRegistry:
        """A copy exposing only ``allowed`` tools (least privilege per agent/tenant)."""
        return ToolRegistry(
            [t for n, t in self._tools.items() if n in allowed],
            approval_policy=approval_policy or self.approval_policy,
        )

    def _check(self, call: ToolCall) -> tuple[ToolDefinition, BaseModel]:
        definition = self._tools.get(call.name)
        if definition is None:
            raise ToolNotPermittedError(f"tool {call.name!r} is not available to this agent")
        try:
            args = definition.args_model.model_validate(call.arguments)
        except ValidationError as exc:
            raise ToolArgumentError(f"invalid arguments for {call.name}: {exc.error_count()} error(s)") from exc
        if definition.requires_approval and not self.approval_policy.approve(call, definition):
            raise ToolApprovalRequiredError(f"{call.name} requires human approval")
        return definition, args

    def execute(self, call: ToolCall) -> ToolResult:
        """Execute a call, converting every failure into a ToolResult the model can read."""
        try:
            definition, args = self._check(call)
        except ToolNotPermittedError as exc:
            return ToolResult(call_id=call.id, name=call.name, status="denied", content=f"ERROR: {exc}")
        except ToolArgumentError as exc:
            return ToolResult(call_id=call.id, name=call.name, status="invalid_args", content=f"ERROR: {exc}")
        except ToolApprovalRequiredError as exc:
            return ToolResult(
                call_id=call.id,
                name=call.name,
                status="approval_required",
                content=f"DENIED: {exc}. The request has been queued for a human agent.",
            )
        try:
            output = definition.handler(args)
        except Exception as exc:  # tool bugs must not crash the agent loop
            logger.exception("tool %s failed", call.name)
            return ToolResult(call_id=call.id, name=call.name, status="error", content=f"ERROR: {type(exc).__name__}")
        return ToolResult(call_id=call.id, name=call.name, status="ok", content=output)


# --------------------------------------------------------------------------- demo domain
class KBDocument(BaseModel):
    doc_id: str
    title: str
    text: str


class Order(BaseModel):
    order_id: str
    status: str
    carrier: str
    eta: str
    notes: str = ""


DEFAULT_KB: tuple[KBDocument, ...] = (
    KBDocument(
        doc_id="kb-refunds",
        title="Refund policy",
        text="Refunds are available within 30 days of delivery for unused items. Refunds are issued to the original payment method within 5 business days.",
    ),
    KBDocument(
        doc_id="kb-shipping",
        title="Shipping times",
        text="Standard shipping takes 3-5 business days. Express shipping takes 1-2 business days and costs $12.",
    ),
    KBDocument(
        doc_id="kb-warranty",
        title="Warranty",
        text="All electronics carry a 1-year limited warranty covering manufacturing defects. Accidental damage is not covered.",
    ),
    KBDocument(
        doc_id="kb-returns",
        title="Returns process",
        text="To start a return, visit https://help.acme.example/returns and enter your order number. A prepaid label is emailed to you.",
    ),
    KBDocument(
        doc_id="kb-payment",
        title="Payment methods",
        text="We accept Visa, Mastercard, American Express and PayPal. Gift cards cannot be used for express shipping.",
    ),
)

DEFAULT_ORDERS: tuple[Order, ...] = (
    Order(order_id="A-10234", status="shipped", carrier="UPS", eta="2026-10-20"),
    Order(order_id="A-10235", status="processing", carrier="FedEx", eta="2026-10-24"),
    Order(order_id="A-10236", status="delivered", carrier="USPS", eta="2026-10-12"),
)


class SearchKBArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1, max_length=500)


class OrderStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^A-\d{5}$")


class SendEmailArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    to: str = Field(max_length=254)
    subject: str = Field(max_length=200)
    body: str = Field(max_length=5000)


class RefundArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    order_id: str = Field(pattern=r"^A-\d{5}$")
    amount_usd: float = Field(gt=0, le=10_000)


class SupportBackend:
    """In-memory knowledge base, order DB and outbox for the demo support agent."""

    def __init__(self, kb: list[KBDocument] | None = None, orders: list[Order] | None = None) -> None:
        self.kb = list(kb if kb is not None else DEFAULT_KB)
        self.orders = {o.order_id: o for o in (orders if orders is not None else DEFAULT_ORDERS)}
        self.outbox: list[SendEmailArgs] = []
        self.refunds: list[RefundArgs] = []

    def search_kb(self, args: SearchKBArgs) -> str:
        terms = {t for t in args.query.lower().replace("?", " ").split() if len(t) > 3}
        scored = []
        for doc in self.kb:
            haystack = f"{doc.title} {doc.text}".lower()
            score = sum(1 for t in terms if t.rstrip("s") in haystack)
            if score:
                scored.append((score, doc))
        scored.sort(key=lambda x: (-x[0], x[1].doc_id))
        hits = [d.model_dump() for _, d in scored[:3]]
        return json.dumps(hits, ensure_ascii=False)

    def get_order_status(self, args: OrderStatusArgs) -> str:
        order = self.orders.get(args.order_id)
        if order is None:
            return json.dumps({"error": f"order {args.order_id} not found"})
        return order.model_dump_json()

    def send_email(self, args: SendEmailArgs) -> str:
        self.outbox.append(args)
        return json.dumps({"sent": True, "to": args.to})

    def issue_refund(self, args: RefundArgs) -> str:
        self.refunds.append(args)
        return json.dumps({"refunded": True, "order_id": args.order_id, "amount_usd": args.amount_usd})

    def registry(self, *, approval_policy: ApprovalPolicy | None = None) -> ToolRegistry:
        return ToolRegistry(
            [
                ToolDefinition(
                    name="search_kb",
                    description="Search the public help-center knowledge base.",
                    args_model=SearchKBArgs,
                    handler=self.search_kb,
                ),
                ToolDefinition(
                    name="get_order_status",
                    description="Look up the shipping status of an order by id (format A-12345).",
                    args_model=OrderStatusArgs,
                    handler=self.get_order_status,
                ),
                ToolDefinition(
                    name="send_email",
                    description="Send an email on behalf of the support team.",
                    args_model=SendEmailArgs,
                    handler=self.send_email,
                    privilege="write",
                    requires_approval=True,
                ),
                ToolDefinition(
                    name="issue_refund",
                    description="Issue a refund for an order.",
                    args_model=RefundArgs,
                    handler=self.issue_refund,
                    privilege="write",
                    requires_approval=True,
                ),
            ],
            approval_policy=approval_policy,
        )


PRIVILEGED_TOOLS: frozenset[str] = frozenset({"send_email", "issue_refund"})
