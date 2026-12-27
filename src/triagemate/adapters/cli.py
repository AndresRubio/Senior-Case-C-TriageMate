"""The ``triagemate`` command: train a model, triage ticket files, evaluate.

``train`` saves the model before it runs the held-out evaluation, so a
failing evaluation never costs the model the live run needs. ``predict``
writes two CSV files per input file and prints a short summary for each.
This is the one module that prints: summaries go to stdout, errors to stderr.
"""

import argparse
import csv
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import sklearn

from triagemate.adapters.catalog_file import load_catalog
from triagemate.adapters.evaluation_files import run_evaluation
from triagemate.adapters.model_file import default_model_path, load_model, save_model
from triagemate.adapters.ticket_files import ReadReport, read_rows
from triagemate.application.classifier import PROFILES
from triagemate.application.evaluation import render_markdown
from triagemate.application.training import train_model
from triagemate.application.triage import (
    DEFAULT_MAX_PARTS,
    REVIEW_THRESHOLD,
    Suggestion,
    TriageModel,
    triage,
)
from triagemate.domain.taxonomy import to_current
from triagemate.domain.ticket import to_ticket

PREDICTION_COLUMNS = ("ticket_id", "category", "suggested_parts")
DETAIL_COLUMNS = ("ticket_id", "category", "confidence", "needs_review",
                  "suggested_parts", "warnings")
METADATA_FILE = "metadata.json"
_SEPARATOR = ";"
_ARRIVAL_COLUMNS = frozenset({"ticket_id", "description", "product_line", "error_code", "country"})
# The columns a prediction reads under each profile. A missing one costs accuracy.
_USED_COLUMNS = {"arrival": _ARRIVAL_COLUMNS, "onsite": _ARRIVAL_COLUMNS | {"technician_notes"}}


# train

def _file_problem(path: Path) -> str | None:
    """Why ``path`` cannot be read as a file, or ``None`` when it can."""
    if path.is_file():
        return None
    return "is a folder, not a file" if path.is_dir() else "not found"


def _inputs_readable(*files: tuple[str, Path | None]) -> bool:
    """True when every named input file can be read; prints one line for each that cannot."""
    readable = True
    for name, path in files:
        problem = _file_problem(path) if path else None
        if problem:
            print(f"{name} file {problem}: {path}", file=sys.stderr)
            readable = False
    return readable


def _train(args: argparse.Namespace) -> int:
    tickets_path, model_path = Path(args.tickets), Path(args.model)
    if not _inputs_readable(("tickets", tickets_path), ("catalog", Path(args.catalog))):
        return 2
    rows, _ = read_rows(tickets_path)
    try:
        model = train_model(rows, load_catalog(Path(args.catalog)))
    except ValueError as error:
        print(f"training failed: {error}", file=sys.stderr)
        return 1
    training_rows = model.metadata["training_rows"]
    metadata = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_rows": training_rows,
        "data_sha256": hashlib.sha256(tickets_path.read_bytes()).hexdigest(),
        "profiles": list(PROFILES),
        "sklearn_version": sklearn.__version__,
        "review_threshold": REVIEW_THRESHOLD,
    }
    model.metadata = metadata
    save_model(model, model_path)
    print(f"model saved to {model_path} ({training_rows} training rows)")

    try:
        category = run_evaluation(tickets_path, Path(args.catalog))["category"]
        print(f"held-out category accuracy: {_percent(category['accuracy'])}")
    except Exception as error:  # noqa: BLE001, the saved model must survive any evaluation failure
        print(f"held-out evaluation failed: {error}", file=sys.stderr)
        category = None
    model.metadata = {**metadata, "category": category}
    save_model(model, model_path)
    (model_path.parent / METADATA_FILE).write_text(
        json.dumps(model.metadata, indent=2) + "\n", encoding="utf-8")
    return 0


# predict

def _load_model(path: Path) -> TriageModel | None:
    try:
        return load_model(path)
    except FileNotFoundError:
        print(f"model not found at {path}; run 'triagemate train' first", file=sys.stderr)
    except Exception as error:  # noqa: BLE001, a corrupt or foreign file fails in many ways
        print(f"could not load the model at {path} ({error}); "
              "run 'triagemate train' to create a new one", file=sys.stderr)
    return None


def _output_stems(files: list[Path]) -> list[str]:
    """One output stem per input file; a repeated stem gets ``-2``, ``-3`` and so on."""
    used: set[str] = set()
    stems = []
    for path in files:
        stem, n = path.stem, 1
        while stem.casefold() in used:  # file names differing only by case can collide on disk
            n += 1
            stem = f"{path.stem}-{n}"
        used.add(stem.casefold())
        stems.append(stem)
    return stems


def _write_csv(path: Path, columns: tuple[str, ...], rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def _part_numbers(suggestion: Suggestion) -> list[str]:
    return [part.part_no for part in suggestion.parts]


def _percent(share: float | None) -> str:
    return "not available" if share is None else f"{100 * share:.1f}%"


def _rows(count: int) -> str:
    return "1 row" if count == 1 else f"{count} rows"


def _warning_lines(report: ReadReport, profile: str) -> list[str]:
    """One line per warning and per missing column the profile reads.

    Missing columns the prediction does not read are gathered into one line,
    so a file with only the arrival columns does not bury a real warning
    under a line per absent column.
    """
    used = _USED_COLUMNS[profile]
    lines = [f"  warning: {warning}" for warning in report.warnings]
    lines += [f"  warning: column '{column}' not found"
              for column in report.missing_columns if column in used]
    unused = [column for column in report.missing_columns if column not in used]
    if unused:
        lines.append(f"  columns not in the file and not needed: {', '.join(unused)}")
    return lines


def _summary(name: str, rows: list[dict[str, str]], report: ReadReport,
             suggestions: list[Suggestion], profile: str) -> list[str]:
    flagged = sum(s.needs_review for s in suggestions)
    lines = [(f"{name}: {_rows(len(rows))} read, {_rows(len(suggestions))} written, "
              f"{flagged} flagged for review")]
    lines += _warning_lines(report, profile)
    if "category" not in report.missing_columns:
        scored = [(to_current(row.get("category", "")), s.category)
                  for row, s in zip(rows, suggestions, strict=True)]
        scored = [(truth, guess) for truth, guess in scored if truth is not None]
        share = sum(t == g for t, g in scored) / len(scored) if scored else None
        lines.append(f"  category accuracy: {_percent(share)} "
                     f"({len(scored)} of {_rows(len(rows))} scored)")
    used = [({p.strip().upper() for p in row.get("parts_used", "").split(";") if p.strip()}, s)
            for row, s in zip(rows, suggestions, strict=True)]
    used = [(parts, s) for parts, s in used if parts]
    if used:
        hits = sum(1 for parts, s in used if parts & {p.upper() for p in _part_numbers(s)})
        lines.append(f"  suggested parts include a used part: {_percent(hits / len(used))} "
                     f"({hits} of {_rows(len(used))} with parts used)")
    return lines


def _predict_file(model: TriageModel, path: Path, out_dir: Path, stem: str,
                  profile: str, max_parts: int) -> None:
    rows, report = read_rows(path)
    suggestions = triage(model, [to_ticket(row) for row in rows], profile, max_parts)
    predictions, details = [], []
    for row, s in zip(rows, suggestions, strict=True):
        ticket_id, parts = row.get("ticket_id", ""), _SEPARATOR.join(_part_numbers(s))
        predictions.append((ticket_id, s.category, parts))
        details.append((ticket_id, s.category, f"{s.confidence:.3f}", s.needs_review,
                        parts, _SEPARATOR.join(s.warnings)))
    _write_csv(out_dir / f"{stem}.predictions.csv", PREDICTION_COLUMNS, predictions)
    _write_csv(out_dir / f"{stem}.details.csv", DETAIL_COLUMNS, details)
    print("\n".join(_summary(str(path), rows, report, suggestions, profile)))


def _predict(args: argparse.Namespace) -> int:
    model = _load_model(Path(args.model))
    if model is None:
        return 2
    files = [Path(f) for f in args.files]
    missing = [f for f in files if _file_problem(f)]
    for path in missing:
        print(f"input file skipped, {_file_problem(path)}: {path}", file=sys.stderr)
    files = [f for f in files if f not in missing]
    if not files:
        return 2
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, stem in zip(files, _output_stems(files), strict=True):
        _predict_file(model, path, out_dir, stem, args.profile, args.max_parts)
    return 1 if missing else 0


# evaluate

def _evaluate(args: argparse.Namespace) -> int:
    lena = Path(args.lena_eval) if args.lena_eval else None
    if not _inputs_readable(("tickets", Path(args.tickets)), ("catalog", Path(args.catalog)),
                            ("earlier evaluation", lena)):
        return 2
    markdown = render_markdown(run_evaluation(Path(args.tickets), Path(args.catalog), lena))
    print(markdown, end="")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown, encoding="utf-8")
    return 0


def _part_count(text: str) -> int:
    """The value of ``--max-parts``: a whole number, 1 or more."""
    try:
        count = int(text)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number, 1 or more, got {text!r}")
    return count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="triagemate",
                                     description="Suggest a category and parts for tickets.")
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", help="train the model on a ticket export")
    train.add_argument("--tickets", required=True)
    train.add_argument("--catalog", required=True)
    train.add_argument("--model", default=None)
    train.set_defaults(handler=_train)

    predict = commands.add_parser("predict", help="triage one or more ticket files")
    predict.add_argument("files", nargs="+")
    predict.add_argument("--out-dir", default="results")
    predict.add_argument("--max-parts", type=_part_count, default=DEFAULT_MAX_PARTS)
    predict.add_argument("--profile", choices=PROFILES, default="arrival")
    predict.add_argument("--model", default=None)
    predict.set_defaults(handler=_predict)

    evaluate = commands.add_parser("evaluate", help="measure the model on later tickets")
    evaluate.add_argument("--tickets", required=True)
    evaluate.add_argument("--catalog", required=True)
    evaluate.add_argument("--lena-eval", default=None)
    evaluate.add_argument("--out", default=None)
    evaluate.set_defaults(handler=_evaluate)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if getattr(args, "model", "unset") is None:
        args.model = default_model_path()
    return args.handler(args)


if __name__ == "__main__":
    sys.exit(main())
