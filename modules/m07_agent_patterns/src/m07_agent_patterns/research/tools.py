"""Search/fetch tool contracts and deterministic in-memory mocks.

The mocks behave like the real thing in the ways that matter to an agent:
relevance-ranked results, *empty* results for niche queries, documents of
mixed provenance (vendor marketing next to peer-reviewed work), and fetch
failures you can inject per URL.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from datetime import date
from typing import Protocol

from .models import Document, SearchHit

logger = logging.getLogger(__name__)

STOPWORDS = frozenset(
    "a an and are as at be by for from in into is it of on or the to vs with what which how does do".split()
)
_TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


class ToolError(RuntimeError):
    """A tool call failed (network, 404, parsing...)."""


class SearchTool(Protocol):
    def search(self, query: str, *, limit: int = 5) -> list[SearchHit]: ...


class FetchTool(Protocol):
    def fetch(self, url: str) -> Document: ...


def tokenize(text: str) -> set[str]:
    return {t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS}


class MockSearchTool:
    """Ranks documents by the fraction of query terms they contain.

    ``min_match`` models a real engine's relevance cut-off: an overly specific
    query whose terms the corpus does not cover returns ``[]``.
    """

    def __init__(self, corpus: Iterable[Document], *, min_match: float = 0.75) -> None:
        self._docs = list(corpus)
        self._index = {str(d.url): tokenize(" ".join([d.title, d.content, *d.tags])) for d in self._docs}
        self.min_match = min_match
        self.queries: list[str] = []

    def search(self, query: str, *, limit: int = 5) -> list[SearchHit]:
        self.queries.append(query)
        terms = tokenize(query)
        if not terms:
            return []
        hits: list[SearchHit] = []
        for doc in self._docs:
            overlap = len(terms & self._index[str(doc.url)]) / len(terms)
            if overlap >= self.min_match:
                hits.append(
                    SearchHit(url=str(doc.url), title=doc.title, snippet=doc.content[:160], score=round(overlap, 3))
                )
        hits.sort(key=lambda h: (-h.score, h.url))
        logger.debug("search %r -> %d hits", query, len(hits))
        return hits[:limit]


class MockFetchTool:
    def __init__(self, corpus: Iterable[Document], *, failing_urls: Iterable[str] = ()) -> None:
        self._docs = {str(d.url): d for d in corpus}
        self._failing = set(failing_urls)
        self.fetched: list[str] = []

    def fetch(self, url: str) -> Document:
        self.fetched.append(url)
        if url in self._failing:
            raise ToolError(f"HTTP 503 fetching {url}")
        try:
            return self._docs[url]
        except KeyError:
            raise ToolError(f"HTTP 404 fetching {url}") from None


def _doc(url: str, title: str, publisher: str, source_type: str, published: date, content: str, *tags: str) -> Document:
    return Document.model_validate(
        {
            "url": url,
            "title": title,
            "publisher": publisher,
            "source_type": source_type,
            "published": published,
            "content": content,
            "tags": tags,
        }
    )


SOLID_STATE_CORPUS: tuple[Document, ...] = (
    _doc(
        "https://journals.example.org/energy-materials/sulfide-electrolyte-review",
        "Sulfide solid electrolytes: progress and persistent barriers",
        "Journal of Energy Materials (fictional)",
        "academic",
        date(2025, 3, 14),
        "Lab-scale solid-state cells with sulfide electrolytes have demonstrated energy density above 400 Wh/kg. "
        "Dendrite penetration at high charging rates remains the dominant failure mode in cells with lithium metal anodes. "
        "Stack pressure requirements of several megapascals complicate pack design for vehicles. "
        "Most published cycle-life results come from coin cells rather than automotive-format pouch cells.",
        "solid-state",
        "battery",
        "electrolyte",
        "energy",
        "density",
    ),
    _doc(
        "https://news.voltacore.example.com/press/2025-gigafactory",
        "VoltaCore announces solid-state gigafactory for 2027",
        "VoltaCore Inc. (fictional vendor)",
        "vendor",
        date(2025, 6, 2),
        "VoltaCore will begin series production of solid-state battery cells in 2027 at its new gigafactory. "
        "The company says its cells deliver 50 percent more range than today's lithium-ion packs. "
        "VoltaCore expects automaker production timeline commitments to follow its pilot deliveries.",
        "solid-state",
        "battery",
        "automaker",
        "production",
        "timeline",
        "announced",
        "manufacturing",
    ),
    _doc(
        "https://www.solidionmotors.example.com/blog/roadmap",
        "Solidion Motors roadmap: solid-state packs in premium models",
        "Solidion Motors (fictional vendor)",
        "vendor",
        date(2025, 9, 20),
        "Solidion Motors plans to ship solid-state battery packs in a premium sedan by 2028. "
        "The company describes its production timeline as on track after successful sample validation.",
        "solid-state",
        "battery",
        "automaker",
        "production",
        "timeline",
        "announced",
    ),
    _doc(
        "https://nel.example.gov/reports/ssb-cost-2025",
        "Manufacturing cost outlook for solid-state batteries",
        "National Energy Laboratory (fictional)",
        "government",
        date(2025, 11, 5),
        "Modeled solid-state battery manufacturing cost is 40 to 90 percent higher per kWh than lithium-ion at current scale. "
        "Cost parity before 2032 requires dry-room free electrolyte processing and yields above 90 percent. "
        "Scale-up of thin lithium metal foil production is a critical bottleneck for solid-state manufacturing.",
        "solid-state",
        "battery",
        "manufacturing",
        "cost",
        "scale",
    ),
    _doc(
        "https://autoweekly.example.com/2026/01/solid-state-delays",
        "Automakers quietly push back solid-state battery launches",
        "Auto Weekly (fictional)",
        "news",
        date(2026, 1, 18),
        "At least three automakers have moved their solid-state battery production timeline from 2027 to 2029 or later. "
        "Engineers cite low pilot-line yields and the difficulty of maintaining stack pressure in large-format cells. "
        "Independent analysis of supplier filings shows pilot volumes below one percent of stated capacity.",
        "solid-state",
        "battery",
        "automaker",
        "production",
        "timeline",
        "delays",
        "independent",
        "analysis",
    ),
    _doc(
        "https://marketlens.example.com/research/ssb-forecast-2030",
        "Solid-state battery market share forecast to 2030",
        "MarketLens Analytics (fictional)",
        "industry_analyst",
        date(2025, 10, 1),
        "Solid-state batteries are forecast to reach 2 to 4 percent of global EV battery demand by 2030. "
        "The forecast assumes premium vehicles adopt first and that semi-solid designs capture early volume. "
        "Downside scenarios with continued yield problems put the 2030 market share below 1 percent.",
        "solid-state",
        "battery",
        "market",
        "share",
        "forecast",
    ),
    _doc(
        "https://journals.example.org/battery-safety/thermal-runaway-ssb",
        "Thermal runaway behaviour of solid-state cells",
        "Battery Safety Letters (fictional)",
        "academic",
        date(2025, 7, 30),
        "Solid-state cells with oxide electrolytes showed delayed thermal runaway onset compared with liquid-electrolyte cells. "
        "Sulfide electrolytes can release hydrogen sulfide when exposed to moisture, creating a distinct safety hazard. "
        "The authors caution that safety advantages measured in small cells have not been verified at pack scale.",
        "solid-state",
        "battery",
        "safety",
        "thermal",
        "runaway",
    ),
    _doc(
        "https://evfanblog.example.net/posts/ssb-hype",
        "Solid-state batteries will make gas cars obsolete by 2027",
        "EV Fan Blog (fictional)",
        "blog",
        date(2019, 4, 1),
        "Solid-state batteries will make every gas car obsolete by 2027 because they charge in five minutes. "
        "Range anxiety will disappear once solid-state packs reach showrooms.",
        "solid-state",
        "battery",
        "hype",
    ),
)


def build_mock_tools(
    *, failing_urls: Iterable[str] = (), min_match: float = 0.75
) -> tuple[MockSearchTool, MockFetchTool]:
    return MockSearchTool(SOLID_STATE_CORPUS, min_match=min_match), MockFetchTool(
        SOLID_STATE_CORPUS, failing_urls=failing_urls
    )
