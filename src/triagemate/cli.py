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
import re
import sys
from datetime import UTC, datetime
from pathlib import Path

import sklearn

from triagemate.classifier import PROFILES, train_classifier
from triagemate.evaluate import (
    labelled_rows,
    render_markdown,
    run_evaluation,
    without_planted_instructions,
)
from triagemate.parts import PartsRanker, load_catalog
from triagemate.pipeline import (
    DEFAULT_MAX_PARTS,
    REVIEW_THRESHOLD,
    Suggestion,
    TriageModel,
    default_model_path,
    triage,
)
from triagemate.taxonomy import to_current
from triagemate.tickets import read_rows, to_ticket

PREDICTION_COLUMNS = ("ticket_id", "category", "suggested_parts")
DETAIL_COLUMNS = ("ticket_id", "category", "confidence", "needs_review",
                  "suggested_parts", "warnings")
METADATA_FILE = "metadata.json"
_SEPARATOR = ";"
_NO_CATEGORY_COLUMN = "column 'category' not found"
_MISSING_COLUMN = re.compile(r"column '([^']+)' not found")
_USED_COLUMNS = frozenset({"ticket_id", "description", "product_line", "error_code", "country"})


# train

def _train(args: argparse.Namespace) -> int:
    tickets_path, model_path = Path(args.tickets), Path(args.model)
    rows, _ = read_rows(tickets_path)
    catalog = load_catalog(Path(args.catalog))
    training = without_planted_instructions(labelled_rows(rows))
    tickets = [to_ticket(row) for row in training]
    labels = [row["category"] for row in training]
    try:
        classifiers = {profile: train_classifier(tickets, labels, profile)
                       for profile in PROFILES}
    except ValueError as error:
        print(f"training failed: {error}", file=sys.stderr)
        return 1
    metadata = {
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "training_rows": len(training),
        "data_sha256": hashlib.sha256(tickets_path.read_bytes()).hexdigest(),
        "profiles": list(PROFILES),
        "sklearn_version": sklearn.__version__,
        "review_threshold": REVIEW_THRESHOLD,
    }
    model = TriageModel(classifiers=classifiers,
                        ranker=PartsRanker.build(catalog, without_planted_instructions(rows)),
                        metadata=metadata)
    model.save(model_path)
    print(f"model saved to {model_path} ({len(training)} training rows)")

    try:
        category = run_evaluation(tickets_path, Path(args.catalog))["category"]
        print(f"held-out category accuracy: {_percent(category['accuracy'])}")
    except Exception as error:  # the saved model must survive any evaluation failure
        print(f"held-out evaluation failed: {error}", file=sys.stderr)
        category = None
    model.metadata = {**metadata, "category": category}
    model.save(model_path)
    (model_path.parent / METADATA_FILE).write_text(
        json.dumps(model.metadata, indent=2) + "\n", encoding="utf-8")
    return 0


# predict

def _load_model(path: Path) -> TriageModel | None:
    try:
        return TriageModel.load(path)
    except FileNotFoundError:
        print(f"model not found at {path}; run 'triagemate train' first", file=sys.stderr)
    except Exception as error:  # a corrupt or foreign file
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


def _warning_lines(warnings: list[str]) -> list[str]:
    """Print warnings in full, except missing columns the prediction does not use.

    Those are gathered into one line, so a file with only the arrival columns
    does not bury a real warning under a line per absent column.
    """
    unused, lines = [], []
    for warning in warnings:
        match = _MISSING_COLUMN.fullmatch(warning)
        if match and match.group(1) not in _USED_COLUMNS:
            unused.append(match.group(1))
        else:
            lines.append(f"  warning: {warning}")
    if unused:
        lines.append(f"  columns not in the file and not needed: {', '.join(unused)}")
    return lines


def _summary(name: str, rows: list[dict[str, str]], warnings: list[str],
             suggestions: list[Suggestion]) -> list[str]:
    flagged = sum(s.needs_review for s in suggestions)
    lines = [f"{name}: {len(rows)} rows read, {len(suggestions)} rows written, "
             f"{flagged} flagged for review"]
    lines += _warning_lines(warnings)
    if _NO_CATEGORY_COLUMN not in warnings:
        scored = [(to_current(row.get("category", "")), s.category)
                  for row, s in zip(rows, suggestions, strict=True)]
        scored = [(truth, guess) for truth, guess in scored if truth is not None]
        share = sum(t == g for t, g in scored) / len(scored) if scored else None
        lines.append(f"  category accuracy: {_percent(share)} "
                     f"({len(scored)} of {len(rows)} rows scored)")
    used = [({p.strip().upper() for p in row.get("parts_used", "").split(";") if p.strip()}, s)
            for row, s in zip(rows, suggestions, strict=True)]
    used = [(parts, s) for parts, s in used if parts]
    if used:
        hits = sum(1 for parts, s in used if parts & {p.upper() for p in _part_numbers(s)})
        lines.append(f"  suggested parts include a used part: {_percent(hits / len(used))} "
                     f"({hits} of {len(used)} rows with parts used)")
    return lines


def _predict_file(model: TriageModel, path: Path, out_dir: Path, stem: str,
                  profile: str, max_parts: int) -> None:
    rows, warnings = read_rows(path)
    suggestions = triage(model, [to_ticket(row) for row in rows], profile, max_parts)
    predictions, details = [], []
    for row, s in zip(rows, suggestions, strict=True):
        ticket_id, parts = row.get("ticket_id", ""), _SEPARATOR.join(_part_numbers(s))
        predictions.append((ticket_id, s.category, parts))
        details.append((ticket_id, s.category, f"{s.confidence:.3f}", s.needs_review,
                        parts, _SEPARATOR.join(s.warnings)))
    _write_csv(out_dir / f"{stem}.predictions.csv", PREDICTION_COLUMNS, predictions)
    _write_csv(out_dir / f"{stem}.details.csv", DETAIL_COLUMNS, details)
    print("\n".join(_summary(str(path), rows, warnings, suggestions)))


def _predict(args: argparse.Namespace) -> int:
    model = _load_model(Path(args.model))
    if model is None:
        return 2
    files = [Path(f) for f in args.files]
    missing = [f for f in files if not f.is_file()]
    for path in missing:
        kind = "is a folder, not a file" if path.is_dir() else "not found"
        print(f"input file skipped, {kind}: {path}", file=sys.stderr)
    files = [f for f in files if f.is_file()]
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
    markdown = render_markdown(run_evaluation(Path(args.tickets), Path(args.catalog), lena))
    print(markdown, end="")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(markdown, encoding="utf-8")
    return 0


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
    predict.add_argument("--max-parts", type=int, default=DEFAULT_MAX_PARTS)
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
