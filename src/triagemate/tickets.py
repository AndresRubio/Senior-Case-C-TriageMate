"""Reading ticket files and turning rows into the fields the model may see.

``read_rows`` accepts the files people actually send: UTF-8 with or without a
byte order mark, UTF-16, Windows cp1252, and comma, semicolon or tab as the
delimiter. Columns are matched by name, so their order and case do not matter.
A missing column or a short row gives empty strings, never ``None``.

``Ticket`` holds only what is known when a ticket arrives or, for the
technician notes, during the visit. Resolution notes, parts used, labor time,
closing time and status stay out of it.
"""

import codecs
import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path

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
    )
)

_DELIMITERS = (",", ";", "\t")
_CONTACT = re.compile(r"contact on site:.*", re.IGNORECASE | re.DOTALL)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# A "+" followed by digits and spaces, 8 or more digits in total.
_PHONE = re.compile(r"\+ *[0-9](?: *[0-9]){7,}")
_NON_DIGITS = re.compile(r"[^0-9]")


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    description: str
    product_line: str
    error_code: str
    country: str
    technician_notes: str


def _decode(data: bytes) -> str:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        # Five byte values are undefined in cp1252, so a strict decode could fail.
        return data.removeprefix(codecs.BOM_UTF8).decode("cp1252", errors="replace")


def _pick_delimiter(header_line: str) -> str:
    return max(_DELIMITERS, key=header_line.count)


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    """Read a ticket file into rows keyed by lower-case column name, plus warnings."""
    text = _decode(Path(path).read_bytes())
    lines = io.StringIO(text, newline="")
    header_line = next((line for line in lines if line.strip()), "")
    reader = csv.reader(io.StringIO(text, newline=""),
                        delimiter=_pick_delimiter(header_line))

    header: list[str] | None = None
    records: list[list[str]] = []
    warnings: list[str] = []
    try:
        for record in reader:
            if not record:
                continue
            if header is None:
                header = [name.strip().lower() for name in record]
            else:
                records.append(record)
    except csv.Error as error:
        warnings.append(f"stopped reading at line {reader.line_num}: {error}")

    positions: dict[str, int] = {}
    for index, name in enumerate(header or []):
        if name:
            positions.setdefault(name, index)
    for column in COLUMNS:
        if column not in positions:
            warnings.append(f"column '{column}' not found")
    names = list(positions) + [c for c in COLUMNS if c not in positions]

    rows = []
    for record in records:
        rows.append({
            name: record[positions[name]]
            if name in positions and positions[name] < len(record) else ""
            for name in names
        })
    return rows, warnings


def clean_text(text: str) -> str:
    """Remove contact details and collapse whitespace."""
    text = _CONTACT.sub("", text)
    text = _EMAIL.sub(" ", text)
    text = _PHONE.sub(" ", text)
    return " ".join(text.split())


def to_ticket(row: dict[str, str]) -> Ticket:
    """Keep the fields known on arrival plus the technician notes."""
    return Ticket(
        ticket_id=row.get("ticket_id", "").strip(),
        description=clean_text(row.get("description", "")),
        product_line=row.get("product_line", "").strip(),
        error_code=row.get("error_code", "").strip(),
        country=row.get("country", "").strip(),
        technician_notes=clean_text(row.get("technician_notes", "")),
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
    """True when the text holds a known phrasing of an instruction to a model."""
    return any(pattern.search(text) for pattern in PLANTED_PATTERNS)
