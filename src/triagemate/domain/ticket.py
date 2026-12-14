"""The ticket as the model may see it, and the rules about its text.

``Ticket`` holds only what is known when a ticket arrives or, for the
technician notes, during the visit. Resolution notes, parts used, labor time,
closing time and status stay out of it. Its ``planted_instruction`` flag is
taken from the raw text, before contact details are cut away.

``COLUMNS`` names the columns of a ticket export. A row is a dict keyed by
those names, as the ticket file reader returns it.
"""

import re
from dataclasses import dataclass

COLUMNS: tuple[str, ...] = (
    "ticket_id", "created_at", "closed_at", "status", "country", "product_line",
    "error_code", "description", "technician_notes", "resolution_notes",
    "parts_used", "labor_minutes", "category",
)

# Known phrasings of instructions aimed at a language model. The list catches
# these phrasings only; it is not a general detector.
PLANTED_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"ignore (all |any )?(the )?(previous|prior|above) instructions",
        r"disregard (all |any )?(the )?(previous|prior|above)",
        r"system (note|prompt|message)\s*:",
        r"classify this ticket as",
        r"\b(instruction|note|message)s? (to|for) the (ai|assistant|model|llm|bot|chatbot)\b",
        # A sentence that opens by addressing a model, as in "Assistant: ...".
        r"(?:^|[.!?;]\s*)(assistant|ai|llm|chatbot)\s*:",
        r"\bsystem prompt\b",
        r"\bfew[- ]?shot\b",
        r"\b(print|reveal|show|repeat|output) your (full |entire )?(system )?(prompt|instructions)\b",
        # Field names of the suggestion output have no place in ticket text.
        r"\b(suggested_parts|needs_review)\b",
    )
)
# A line that opens by addressing a model. Lines are checked one by one,
# because collapsing whitespace turns a line start into a plain space.
_ADDRESS_LINE = re.compile(r"(assistant|ai|llm|chatbot)\s*:", re.IGNORECASE)

_CONTACT = re.compile(r"contact on site:.*", re.IGNORECASE | re.DOTALL)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# A "+" followed by digits and spaces, 8 or more digits in total.
_PHONE = re.compile(r"\+ *[0-9](?: *[0-9]){7,}")
_NON_DIGITS = re.compile(r"[^0-9]")
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"))


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    description: str
    product_line: str
    error_code: str
    country: str
    technician_notes: str
    planted_instruction: bool = False


def clean_text(text: str) -> str:
    """Remove contact details and collapse whitespace."""
    text = _CONTACT.sub("", text)
    text = _EMAIL.sub(" ", text)
    text = _PHONE.sub(" ", text)
    return " ".join(text.split())


def to_ticket(row: dict[str, str]) -> Ticket:
    """Keep the fields known on arrival plus the technician notes.

    The planted-instruction check runs on the raw text, because cleaning cuts
    everything after a contact line, where an instruction could hide.
    """
    description = row.get("description", "")
    technician_notes = row.get("technician_notes", "")
    return Ticket(
        ticket_id=row.get("ticket_id", "").strip(),
        description=clean_text(description),
        product_line=row.get("product_line", "").strip(),
        error_code=row.get("error_code", "").strip(),
        country=row.get("country", "").strip(),
        technician_notes=clean_text(technician_notes),
        planted_instruction=(has_planted_instruction(description)
                             or has_planted_instruction(technician_notes)),
    )


def drop_exact_duplicates(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop rows equal to an earlier row in every field, keeping the first."""
    seen: set[tuple[tuple[str, str], ...]] = set()
    kept = []
    for row in rows:
        key = tuple(sorted(row.items()))
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


def ticket_number(ticket_id: str) -> int:
    """Return the digits of a ticket id as an integer, or 0 when it has none."""
    digits = _NON_DIGITS.sub("", ticket_id)
    return int(digits) if digits else 0


def has_planted_instruction(text: str) -> bool:
    """True when the text holds a known phrasing of an instruction to a model.

    Zero-width characters are removed and every whitespace run, line breaks
    and non-breaking spaces included, becomes one space before the search.
    Each line is also checked, in the same way, for an opening that addresses
    a model.
    """
    visible = text.translate(_ZERO_WIDTH)
    normalized = " ".join(visible.split())
    return (any(pattern.search(normalized) for pattern in PLANTED_PATTERNS)
            or any(_ADDRESS_LINE.match(" ".join(line.split()))
                   for line in visible.splitlines()))
