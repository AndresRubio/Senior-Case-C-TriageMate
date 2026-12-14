"""The parts catalog and the ranking of parts by past use.

``load_catalog`` reads the catalog file into ``Part`` records keyed by part
number. Part numbers and statuses are stored trimmed and in upper case.
``resolve_active`` treats its input the same way, so case never matters.

A discontinued part points to its successor through ``superseded_by``.
``resolve_active`` follows that chain to the first active part, or gives
``None`` when the chain breaks or loops.

``PartsRanker`` counts how often each active part was fitted, crediting a
discontinued part's use to its active successor. Parts are ranked within one
cell of the catalog: a part group (a category code) and a product family.
"""

import csv
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ACTIVE = "ACTIVE"
REQUIRED_COLUMNS: tuple[str, ...] = (
    "part_no", "description", "part_group", "product_family", "status", "superseded_by",
)


@dataclass(frozen=True)
class Part:
    part_no: str
    description: str
    part_group: str
    product_family: str
    status: str
    superseded_by: str


@dataclass(frozen=True)
class PartSuggestion:
    part_no: str
    description: str
    share: float


def _part_key(part_no: str) -> str:
    return part_no.strip().upper()


def load_catalog(path: Path) -> dict[str, Part]:
    """Read the catalog; the first row wins when a part number repeats.

    Raises ``ValueError`` naming any required column the file lacks.
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        records = csv.reader(f)
        header = [cell.strip().lower() for cell in next(records, [])]
        missing = [name for name in REQUIRED_COLUMNS if name not in header]
        if missing:
            raise ValueError(f"parts catalog lacks column(s): {', '.join(missing)}")
        index = {name: header.index(name) for name in REQUIRED_COLUMNS}
        catalog: dict[str, Part] = {}
        for record in records:
            cells = {name: record[i].strip() if i < len(record) else ""
                     for name, i in index.items()}
            part_no = _part_key(cells["part_no"])
            if not part_no or part_no in catalog:
                continue
            catalog[part_no] = Part(
                part_no=part_no,
                description=cells["description"],
                part_group=cells["part_group"],
                product_family=cells["product_family"],
                status=cells["status"].upper(),
                superseded_by=_part_key(cells["superseded_by"]),
            )
    return catalog


def resolve_active(part_no: str, catalog: dict[str, Part]) -> str | None:
    """Follow ``superseded_by`` to an active part; ``None`` on a gap or a loop."""
    key = _part_key(part_no)
    seen: set[str] = set()
    while key and key not in seen and key in catalog:
        part = catalog[key]
        if part.status == ACTIVE:
            return key
        seen.add(key)
        key = _part_key(part.superseded_by)
    return None


def family_of(product_line: str, families: Iterable[str]) -> str | None:
    """The family whose name is the product line's first word, ignoring case."""
    words = product_line.split()
    if not words:
        return None
    first = words[0].casefold()
    return next((family for family in families if family.casefold() == first), None)


def _used_parts(rows: list[dict[str, str]], catalog: dict[str, Part]) -> Counter[str]:
    """Count each fitted part, credited to the active part it resolves to."""
    uses: Counter[str] = Counter()
    for row in rows:
        for token in (row.get("parts_used") or "").split(";"):
            active = resolve_active(token, catalog)
            if active is not None:
                uses[active] += 1
    return uses


class PartsRanker:
    """Active parts per (part group, product family), most used first."""

    def __init__(self, ranked: dict[tuple[str, str], tuple[PartSuggestion, ...]],
                 families: tuple[str, ...]):
        self._ranked = dict(ranked)
        self.families = families

    @classmethod
    def build(cls, catalog: dict[str, Part], rows: list[dict[str, str]]) -> "PartsRanker":
        uses = _used_parts(rows, catalog)
        cells: dict[tuple[str, str], list[Part]] = {}
        for part in catalog.values():
            if part.status == ACTIVE:
                cells.setdefault((part.part_group, part.product_family), []).append(part)
        ranked = {}
        for cell, parts in cells.items():
            total = sum(uses[p.part_no] for p in parts)
            ordered = sorted(parts, key=lambda p: (-uses[p.part_no], p.part_no))
            ranked[cell] = tuple(
                PartSuggestion(p.part_no, p.description,
                               uses[p.part_no] / total if total else 0.0)
                for p in ordered
            )
        families = tuple(sorted({p.product_family for p in catalog.values() if p.product_family}))
        return cls(ranked, families)

    def suggest(self, category: str, product_line: str,
                max_parts: int = 3) -> list[PartSuggestion]:
        """Up to ``max_parts`` parts for the category and the line's family."""
        family = family_of(product_line, self.families)
        if family is None or max_parts <= 0:
            return []
        return list(self._ranked.get((category, family), ())[:max_parts])
