"""Choosing the rows an evaluation or a training run may use.

Labelled tickets are split by ticket number: the models learn from the earlier
ones and are measured on the latest. Tickets with instruction-like text are
left out of training but still count when they fall in the test set.
"""

from triagemate.domain.taxonomy import CATEGORIES, normalize_label
from triagemate.domain.ticket import (
    drop_exact_duplicates,
    has_planted_instruction,
    ticket_number,
)

TEST_FRACTION = 0.2


def labelled_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Rows with a current category code, exact duplicates dropped.

    The category is replaced by its code spelling. Old-taxonomy labels are not
    mapped in. Returns new dicts; the input is not changed.
    """
    kept = []
    for row in drop_exact_duplicates(rows):
        label = normalize_label(row.get("category", ""))
        if label in CATEGORIES:
            kept.append({**row, "category": label})
    return kept


def _is_planted(row: dict[str, str]) -> bool:
    return (has_planted_instruction(row.get("description", ""))
            or has_planted_instruction(row.get("technician_notes", "")))


def without_planted_instructions(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Rows whose description and technician notes hold no instruction-like text.

    Apply this to training rows only, so such a ticket still counts in a test set.
    """
    return [row for row in rows if not _is_planted(row)]


def row_number(row: dict[str, str]) -> int:
    """The number in the row's ticket id, 0 when it has none."""
    return ticket_number(row.get("ticket_id", ""))


def time_split(rows: list[dict], test_fraction: float = TEST_FRACTION
               ) -> tuple[list[dict], list[dict]]:
    """Sort by ticket number and return (training rows, test rows).

    The test set is the last ``round(len(rows) * test_fraction)`` rows, at
    least one and, with two or more rows, at most all but one. The sort is
    stable, and ids without digits count as number 0, so they come first.
    """
    ordered = sorted(rows, key=row_number)
    if not ordered:
        return [], []
    size = max(1, round(len(ordered) * test_fraction))
    if len(ordered) >= 2:
        size = min(size, len(ordered) - 1)
    cut = len(ordered) - size
    return ordered[:cut], ordered[cut:]
