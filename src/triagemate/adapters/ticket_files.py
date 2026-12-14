"""Reading ticket files into rows.

``read_rows`` accepts the files people actually send: UTF-8 with or without a
byte order mark, UTF-16, Windows cp1252, and comma, semicolon or tab as the
delimiter. Columns are matched by name, so their order and case do not matter.
A missing column or a short row gives empty strings, never ``None``.

Beside the rows, ``read_rows`` returns a ``ReadReport``. Its warnings are text
for a person. The export columns the file lacks are listed as names, so a
caller never has to read them out of a message.
"""

import codecs
import csv
import io
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from triagemate.domain.ticket import COLUMNS

_DELIMITERS = (",", ";", "\t")
_REPLACEMENT = "\ufffd"
_HEADER_SEARCH_LINES = 5


@dataclass(frozen=True)
class ReadReport:
    """How a read went: every recovery, and the export columns the file lacks.

    ``missing_columns`` follows the order of ``COLUMNS``.
    """

    warnings: tuple[str, ...]
    missing_columns: tuple[str, ...]


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def _decode(data: bytes) -> tuple[str, list[str]]:
    """Decode file bytes, with a warning whenever a fallback was needed."""
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        try:
            return data.decode("utf-16"), []
        except UnicodeDecodeError:
            text = data.decode("utf-16", errors="replace")
            replaced = _plural(text.count(_REPLACEMENT), "character")
            return text, [f"file is not valid UTF-16; decoded with {replaced} replaced"]
    try:
        return data.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        pass
    # Mostly valid UTF-8 with a few stray bytes stays UTF-8; anything else is
    # taken for cp1252, which a strict UTF-8 decode always rejects on accents.
    as_utf8 = data.decode("utf-8-sig", errors="replace")
    replacements = as_utf8.count(_REPLACEMENT)
    valid_non_ascii = sum(ch > "\x7f" for ch in as_utf8) - replacements
    if valid_non_ascii > replacements:
        escaped = data.decode("utf-8", errors="surrogateescape")
        invalid = sum("\udc80" <= ch <= "\udcff" for ch in escaped)
        return as_utf8, [("file is not valid UTF-8; decoded as UTF-8 with "
                          f"{_plural(invalid, 'invalid byte')} replaced")]
    # Five byte values are undefined in cp1252, so a strict decode could fail.
    text = data.removeprefix(codecs.BOM_UTF8).decode("cp1252", errors="replace")
    warning = "file is not valid UTF-8; decoded as cp1252"
    undefined = text.count(_REPLACEMENT)
    if undefined:
        warning += f" with {_plural(undefined, 'undefined byte')} replaced"
    return text, [warning]


def _pick_delimiter(header_line: str) -> str:
    return max(_DELIMITERS, key=header_line.count)


def _header_name(cell: str) -> str:
    return cell.replace("\ufeff", "").strip().lower()


def _split_line(line: str) -> tuple[str, list[str]]:
    delimiter = _pick_delimiter(line)
    return delimiter, next(csv.reader([line], delimiter=delimiter), [])


def _is_blank(record: list[str]) -> bool:
    return not record or (len(record) == 1 and not record[0].strip())


def _read_records(reader, offset: int, width: int, delimiter: str,
                  warnings: list[str]) -> list[list[str]]:
    """Read data records, counting the ones that look malformed.

    ``offset`` is the number of file lines before the reader's first line, so
    that warnings give line numbers in the file.
    """
    records: list[list[str]] = []
    issues: dict[str, list[int]] = {}

    def note(label: str, line: int, count: int = 1) -> None:
        issues.setdefault(label, [0, line])[0] += count

    previous = reader.line_num
    try:
        for record in reader:
            line = offset + previous + 1
            previous = reader.line_num
            if _is_blank(record):
                continue
            if len(record) < width:
                note("records with fewer cells than the header", line)
            elif len(record) > width:
                note("records with more cells than the header", line)
            broken = sum(delimiter in cell and ("\n" in cell or "\r" in cell)
                         for cell in record)
            if broken:
                note("cells holding a line break and the delimiter, "
                     "which usually means an unbalanced quote", line, broken)
            records.append(record)
    except csv.Error as error:
        warnings.append(f"stopped reading at line {offset + reader.line_num}: {error}")
    warnings.extend(f"{label}: {count}, first at line {line}"
                    for label, (count, line) in issues.items())
    return records


def _parse(lines: list[str], warnings: list[str]) -> tuple[list[str] | None, list[list[str]]]:
    """Find the header among the first non-blank lines, then read the records."""
    candidates = list(islice((i for i, line in enumerate(lines) if line.strip()),
                             _HEADER_SEARCH_LINES))
    if not candidates:
        return None, []
    found = False
    for skipped, index in enumerate(candidates):
        delimiter, cells = _split_line(lines[index])
        if any(_header_name(cell) in COLUMNS for cell in cells):
            found = True
            if skipped:
                warnings.append(f"skipped {_plural(skipped, 'line')} above the header")
            break
    if not found:
        index = candidates[0]
        delimiter, cells = _split_line(lines[index])

    reader = csv.reader(lines[index:], delimiter=delimiter)
    if not found and len(cells) == len(COLUMNS):
        warnings.append("no header row found; every line was read as data "
                        "in the export's column order")
        header = list(COLUMNS)
    else:
        if not found:
            warnings.append("no header row found; the first line was used as the header")
        header = [_header_name(cell) for cell in next(reader, [])]
    return header, _read_records(reader, index, len(header), delimiter, warnings)


def read_rows(path: Path) -> tuple[list[dict[str, str]], ReadReport]:
    """Read a ticket file into rows keyed by lower-case column name, plus a report.

    Nothing raises on a malformed file. Rows are returned as far as they can be
    read, and every recovery is named in the report's warnings. A missing
    export column is not a warning: it is listed in ``missing_columns`` and
    reads as empty in every row.
    """
    text, warnings = _decode(Path(path).read_bytes())
    lines = io.StringIO(text, newline="").readlines()
    # No field can be longer than the whole text. The csv limit is global to
    # the process, so it is raised only for this read and then restored.
    previous_limit = csv.field_size_limit()
    csv.field_size_limit(max(previous_limit, len(text)))
    try:
        header, records = _parse(lines, warnings)
    finally:
        csv.field_size_limit(previous_limit)

    positions: dict[str, int] = {}
    for index, name in enumerate(header or []):
        if name:
            positions.setdefault(name, index)
    missing = tuple(column for column in COLUMNS if column not in positions)
    names = [*positions, *missing]

    rows = []
    for record in records:
        rows.append({
            name: record[positions[name]]
            if name in positions and positions[name] < len(record) else ""
            for name in names
        })
    return rows, ReadReport(warnings=tuple(warnings), missing_columns=missing)
