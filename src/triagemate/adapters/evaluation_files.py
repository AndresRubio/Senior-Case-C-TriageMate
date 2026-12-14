"""Running an evaluation straight from files."""

from pathlib import Path

from triagemate.adapters.catalog_file import load_catalog
from triagemate.adapters.ticket_files import read_rows
from triagemate.application.evaluation import evaluate


def run_evaluation(tickets_path: Path, catalog_path: Path,
                   lena_eval_path: Path | None = None) -> dict:
    """Read the export, the catalog and, when given, the earlier evaluation file, then evaluate.

    Raises what ``evaluate`` and ``load_catalog`` raise.
    """
    rows, _ = read_rows(tickets_path)
    earlier_rows = None if lena_eval_path is None else read_rows(lena_eval_path)[0]
    return evaluate(rows, load_catalog(catalog_path), earlier_rows)
