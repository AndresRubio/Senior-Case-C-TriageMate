"""Shared fixtures: a small synthetic parts catalog and ticket export.

Nothing here comes from the real export. Every row is generated from the
templates below so that tests stay small and deterministic.
"""

import csv
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from triagemate.adapters.catalog_file import load_catalog
from triagemate.adapters.model_file import save_model
from triagemate.adapters.ticket_files import read_rows
from triagemate.application.classifier import PROFILES, train_classifier
from triagemate.application.triage import TriageModel
from triagemate.domain.parts import PartsRanker
from triagemate.domain.ticket import to_ticket

CATALOG_COLUMNS = ("part_no", "description", "part_group", "product_family",
                   "status", "superseded_by", "unit_price_eur")

EXPORT_COLUMNS = ("ticket_id", "created_at", "closed_at", "status", "country",
                  "product_line", "error_code", "description", "technician_notes",
                  "resolution_notes", "parts_used", "labor_minutes", "category")

FAMILY_CODES = {"Glide": "1", "Swing": "2"}
GROUP_PARTS = {"SENSOR_SAFETY": ("1", "Safety sensor"), "LOCKING": ("2", "Motor lock")}

PRODUCT_LINES = {"Glide S": "Glide", "Swing Pro": "Swing"}
CATEGORIES = ("SENSOR_SAFETY", "LOCKING", "OTHER")
ERROR_CODES = {"SENSOR_SAFETY": "E301", "LOCKING": "E601", "OTHER": ""}

DESCRIPTIONS = {
    ("SENSOR_SAFETY", "de"): ("Lila Tür reagiert nicht auf Besucher",
                              "Sicherheitssensor löst ständig aus, Tür bleibt offen",
                              "Radarmelder erkennt Fußgänger nicht"),
    ("SENSOR_SAFETY", "en"): ("Door does not detect people walking up",
                              "Safety beam keeps triggering, door stays open",
                              "Motion sensor misses pedestrians"),
    ("LOCKING", "de"): ("Tür verriegelt nachts nicht",
                        "Riegel klemmt, Tür lässt sich nicht abschließen",
                        "Verriegelung öffnet nicht mit Schlüsselschalter"),
    ("LOCKING", "en"): ("Door does not lock at night",
                        "Bolt jammed, door cannot be locked",
                        "Lock will not release with key switch"),
    ("OTHER", "de"): ("Kunde wünscht Wartungstermin",
                      "Rechnungsfrage zum letzten Einsatz",
                      "Beschilderung an der Glasfront fehlt"),
    ("OTHER", "en"): ("Customer requests a maintenance appointment",
                      "Question about the invoice for the last visit",
                      "Signage on the glass front is missing"),
}

TECHNICIAN_NOTES = {
    "SENSOR_SAFETY": "Sensor field misaligned",
    "LOCKING": "Lock bolt worn",
    "OTHER": "Nothing odd was found",
}

CONTACT = " Contact on site: Ana Test, +49 170 0000000, ana@example-customer.de"


def _part_no(family: str, group: str, n: int) -> str:
    return f"CV-1{FAMILY_CODES[family]}{GROUP_PARTS[group][0]}0{n}"


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[dict[str, str]]) -> Path:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _catalog_rows() -> list[dict[str, str]]:
    rows = []
    for family in FAMILY_CODES:
        for group, (_, name) in GROUP_PARTS.items():
            for n, variant in enumerate("ABC", start=1):
                rows.append({"part_no": _part_no(family, group, n),
                             "description": f"{name}, {family} series, variant {variant}",
                             "part_group": group, "product_family": family,
                             "status": "ACTIVE", "superseded_by": "",
                             "unit_price_eur": f"{40 + 10 * n}.00"})
    chain = (("CV-00001", "DISCONTINUED", "CV-00002"),
             ("CV-00002", "DISCONTINUED", "CV-00003"),
             ("CV-00003", "ACTIVE", ""))
    for part_no, status, successor in chain:
        rows.append({"part_no": part_no,
                     "description": "Safety sensor, Glide series, legacy",
                     "part_group": "SENSOR_SAFETY", "product_family": "Glide",
                     "status": status, "superseded_by": successor,
                     "unit_price_eur": "55.00"})
    return rows


def _parts_used(category: str, family: str, k: int) -> list[str]:
    """Parts fitted on the k-th ticket of a cell: the first part always, one other sometimes."""
    if category == "OTHER":
        return []
    cell = [_part_no(family, category, n) for n in (1, 2, 3)]
    if (category, family) == ("SENSOR_SAFETY", "Glide"):
        cell.append("CV-00001")
    extra = cell[k % len(cell)]
    return [cell[0]] if extra == cell[0] else [cell[0], extra]


def _export_rows(count: int = 120) -> list[dict[str, str]]:
    start = datetime(2025, 3, 3, 8, 0)
    rows = []
    for i in range(count):
        category = CATEGORIES[i % 3]
        k = i // 3
        product_line = tuple(PRODUCT_LINES)[k % 2]
        lang, country = (("de", "DE"), ("en", "UK"))[(k // 2) % 2]
        description = DESCRIPTIONS[(category, lang)][k % 3]
        if i % 25 == 7:
            description += CONTACT
        created = start + timedelta(hours=7 * i)
        closed = i % 10 != 9
        # k // 2 counts the tickets within one category and product line.
        parts = _parts_used(category, PRODUCT_LINES[product_line], k // 2) if closed else []
        if not closed:
            resolution = ""
        elif parts:
            resolution = f"Replaced {category.lower().replace('_', ' ')} parts ({', '.join(parts)})"
        else:
            resolution = "Explained settings to customer, no parts needed"
        rows.append({
            "ticket_id": f"SR-{200000 + i}",
            "created_at": created.strftime("%Y-%m-%dT%H:%M:%S"),
            "closed_at": (created + timedelta(hours=20)).strftime("%Y-%m-%dT%H:%M:%S") if closed else "",
            "status": "CLOSED" if closed else "OPEN",
            "country": country,
            "product_line": product_line,
            "error_code": ERROR_CODES[category],
            "description": description,
            "technician_notes": TECHNICIAN_NOTES[category] if closed else "",
            "resolution_notes": resolution,
            "parts_used": ";".join(parts),
            "labor_minutes": str(30 + 5 * (i % 7)) if closed else "",
            "category": category,
        })
    return rows


@pytest.fixture
def catalog_path(tmp_path: Path) -> Path:
    return _write_csv(tmp_path / "parts_catalog.csv", CATALOG_COLUMNS, _catalog_rows())


@pytest.fixture
def export_path(tmp_path: Path) -> Path:
    return _write_csv(tmp_path / "service_tickets.csv", EXPORT_COLUMNS, _export_rows())


@pytest.fixture
def model(export_path: Path, catalog_path: Path) -> TriageModel:
    """Both profiles trained on the fixture export, parts ranked from the fixture catalog."""
    rows, _ = read_rows(export_path)
    catalog = load_catalog(catalog_path)
    tickets = [to_ticket(row) for row in rows]
    labels = [row["category"] for row in rows]
    return TriageModel(
        classifiers={profile: train_classifier(tickets, labels, profile) for profile in PROFILES},
        ranker=PartsRanker.build(catalog, rows),
        metadata={},
    )


@pytest.fixture
def model_path(model: TriageModel, tmp_path: Path) -> Path:
    """The ``model`` fixture saved to a file."""
    path = tmp_path / "model" / "triagemate.joblib"
    save_model(model, path)
    return path
