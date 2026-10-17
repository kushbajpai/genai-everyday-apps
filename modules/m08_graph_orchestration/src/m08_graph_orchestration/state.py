"""Typed state schemas with per-channel reducers.

A state schema is a ``TypedDict``. Each key is a *channel*. A channel's
*reducer* decides how a node's partial update is folded into the current value:

    class MyState(TypedDict, total=False):
        question: str                                   # default: replace
        messages: Annotated[list[dict], append_list]    # accumulate
        attempts: Annotated[int, add_int]               # counter

Nodes never return the full state -- they return a *partial update* (a dict
with only the channels they own). The engine applies it with
:meth:`StateSchema.apply`, which is the single place where state changes.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, get_args, get_origin, get_type_hints

from .errors import GraphDefinitionError, InvalidUpdateError

logger = logging.getLogger(__name__)

Reducer = Callable[[Any, Any], Any]


# --------------------------------------------------------------------------- #
# Reducers. Contract: ``reducer(current, update) -> new``. ``current`` is
# ``None`` when the channel has never been written. Reducers must be pure and
# must not mutate their inputs (checkpoints hold references to old values).
# --------------------------------------------------------------------------- #


def replace(current: Any, update: Any) -> Any:  # noqa: ARG001 - signature is the contract
    """Last write wins. The default reducer for un-annotated channels."""
    return update


def append_list(current: list[Any] | None, update: Any) -> list[Any]:
    """Append an item (or extend with a list of items). Never mutates ``current``."""
    base = list(current) if current else []
    if isinstance(update, list):
        return base + update
    return base + [update]


def merge_dict(current: Mapping[str, Any] | None, update: Mapping[str, Any] | None) -> dict[str, Any]:
    """Shallow-merge ``update`` into ``current``. ``None`` update is a no-op."""
    base = dict(current) if current else {}
    if update is None:
        return base
    if not isinstance(update, Mapping):
        raise TypeError(f"merge_dict expects a mapping, got {type(update).__name__}")
    base.update(update)
    return base


def add_int(current: int | None, update: int) -> int:
    """Integer counter. Use for attempt counters that drive loop exits."""
    if not isinstance(update, int) or isinstance(update, bool):
        raise TypeError(f"add_int expects int, got {type(update).__name__}")
    return (current or 0) + update


@dataclass(frozen=True, slots=True)
class Channel:
    """One key of the state schema and the reducer that owns its updates."""

    name: str
    reducer: Reducer


class StateSchema:
    """Introspects a ``TypedDict`` once and applies validated partial updates."""

    def __init__(self, schema: type) -> None:
        try:
            hints = get_type_hints(schema, include_extras=True)
        except Exception as exc:  # unresolved forward refs etc.
            raise GraphDefinitionError(f"cannot introspect state schema {schema!r}: {exc}") from exc
        if not hints:
            raise GraphDefinitionError(f"state schema {schema!r} declares no channels")
        self.schema = schema
        self.channels: dict[str, Channel] = {}
        for name, hint in hints.items():
            reducer: Reducer = replace
            if get_origin(hint) is Annotated:
                reducers = [m for m in get_args(hint)[1:] if callable(m)]
                if len(reducers) > 1:
                    raise GraphDefinitionError(f"channel {name!r} declares more than one reducer")
                if reducers:
                    reducer = reducers[0]
            self.channels[name] = Channel(name=name, reducer=reducer)

    def apply(self, state: Mapping[str, Any], update: Mapping[str, Any] | None, *, node: str) -> dict[str, Any]:
        """Return a *new* state dict with ``update`` folded in via each channel's reducer.

        Raises :class:`InvalidUpdateError` for unknown channels, non-mapping
        updates, reducer type errors, or values that are not JSON-serializable
        (they could not be checkpointed, so we fail at the source node instead
        of at persistence time with a confusing stack trace).
        """
        if update is None:
            return dict(state)
        if not isinstance(update, Mapping):
            raise InvalidUpdateError(f"node {node!r} returned {type(update).__name__}, expected a mapping or None")
        unknown = set(update) - set(self.channels)
        if unknown:
            raise InvalidUpdateError(f"node {node!r} wrote unknown channel(s): {sorted(unknown)}")
        try:
            json.dumps(update, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise InvalidUpdateError(f"node {node!r} returned a non-JSON-serializable update: {exc}") from exc

        new_state = dict(state)
        for key, value in update.items():
            channel = self.channels[key]
            try:
                new_state[key] = channel.reducer(state.get(key), value)
            except (TypeError, ValueError) as exc:
                raise InvalidUpdateError(f"reducer for channel {key!r} rejected update from {node!r}: {exc}") from exc
        logger.debug("node=%s updated channels=%s", node, sorted(update))
        return new_state
