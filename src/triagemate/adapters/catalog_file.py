"""Reading the parts catalog file into ``Part`` records keyed by part number."""

import csv
from pathlib import Path

from triagemate.domain.parts import Part, part_key

REQUIRED_COLUMNS: tuple[str, ...] = (
    "part_no", "description", "part_group", "product_family", "status", "superseded_by",
)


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
            part_no = part_key(cells["part_no"])
            if not part_no or part_no in catalog:
                continue
            catalog[part_no] = Part(
                part_no=part_no,
                description=cells["description"],
                part_group=cells["part_group"],
                product_family=cells["product_family"],
                status=cells["status"].upper(),
                superseded_by=part_key(cells["superseded_by"]),
            )
    return catalog
