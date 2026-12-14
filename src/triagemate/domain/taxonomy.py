"""The current category taxonomy and the mapping from old labels to it.

The taxonomy ships with the package as ``data/category_taxonomy_v2.csv``.
Each row holds a current code and the old (v1) code it replaced. An old code
maps to a current one only when it appears on exactly one row; an old code
that was split across several current codes has no single answer.
"""

import csv
import io
import re
from collections import Counter
from importlib import resources

_TAXONOMY_FILE = "category_taxonomy_v2.csv"
_SEPARATORS = re.compile(r"[\s_-]+")


def normalize_label(raw: str) -> str:
    """Return ``raw`` in code spelling: trimmed, upper case, words joined by ``_``."""
    return _SEPARATORS.sub("_", raw.strip()).upper()


def _load_rows() -> list[dict[str, str]]:
    text = (
        resources.files("triagemate")
        .joinpath("data", _TAXONOMY_FILE)
        .read_text(encoding="utf-8")
    )
    return list(csv.DictReader(io.StringIO(text)))


def _one_to_one_old_codes(rows: list[dict[str, str]]) -> dict[str, str]:
    old_codes = [normalize_label(row["v1_code"]) for row in rows]
    uses = Counter(old_codes)
    return {
        old: row["code"]
        for old, row in zip(old_codes, rows)
        if uses[old] == 1
    }


_ROWS = _load_rows()

CATEGORIES: tuple[str, ...] = tuple(row["code"] for row in _ROWS)
_OLD_TO_CURRENT = _one_to_one_old_codes(_ROWS)


def to_current(raw: str) -> str | None:
    """Return the current code for a current or old label, or None if there is none."""
    label = normalize_label(raw)
    if label in CATEGORIES:
        return label
    return _OLD_TO_CURRENT.get(label)
