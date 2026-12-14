"""Measuring the classifier and the parts suggestions on later tickets.

Labelled tickets are split by ticket number: the models learn from the earlier
ones and are measured on the latest. Nothing from a test ticket reaches a
model, its parts included, and no training row may share a ticket number with
a test row. Tickets with instruction-like text are left out of training but
still count when they fall in the test set.

Every test ticket counts in every measure that applies to it. None is dropped
for low confidence or missing fields. A share of nothing is ``None``, never 0.

The report is a plain dict of JSON values. ``render_markdown`` turns it into
the tables for ``docs/evaluation.md``. This module reads files only through
``read_rows`` and ``load_catalog`` and writes nothing.
"""

import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from triagemate.classifier import PROFILES, predict, train_classifier
from triagemate.parts import Part, PartsRanker, load_catalog, resolve_active
from triagemate.pipeline import (
    REVIEW_THRESHOLD,
    Suggestion,
    TriageModel,
    suggest_parts,
    triage,
)
from triagemate.taxonomy import CATEGORIES, normalize_label
from triagemate.tickets import (
    Ticket,
    drop_exact_duplicates,
    has_planted_instruction,
    read_rows,
    ticket_number,
    to_ticket,
)

VAGUE = (r"details unbekannt|funktioniert nicht|problem mit|defekt$|komisch|out of order|"
         r"details unknown|problem with|not working|faulty|pas de détails|behaves strangely|"
         r"ne fonctionne|problème|hors service")
_VAGUE = re.compile(VAGUE, re.IGNORECASE)

THRESHOLDS: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9)
PARTS_KS: tuple[int, ...] = (1, 3, 5, 8)
TEST_FRACTION = 0.2
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_LEVEL = 0.95
BOOTSTRAP_SEED = 6


# Selecting rows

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


def _number(row: dict[str, str]) -> int:
    return ticket_number(row.get("ticket_id", ""))


def time_split(rows: list[dict], test_fraction: float = TEST_FRACTION
               ) -> tuple[list[dict], list[dict]]:
    """Sort by ticket number and return (training rows, test rows).

    The test set is the last ``round(len(rows) * test_fraction)`` rows, at
    least one and, with two or more rows, at most all but one. The sort is
    stable, and ids without digits count as number 0, so they come first.
    """
    ordered = sorted(rows, key=_number)
    if not ordered:
        return [], []
    size = max(1, round(len(ordered) * test_fraction))
    if len(ordered) >= 2:
        size = min(size, len(ordered) - 1)
    cut = len(ordered) - size
    return ordered[:cut], ordered[cut:]


# Measures

def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _accuracy_block(hits: list[bool]) -> dict:
    correct = sum(hits)
    return {"n": len(hits), "correct": correct, "accuracy": _share(correct, len(hits))}


def _taxonomy_order(codes: Iterable[str]) -> list[str]:
    """Current codes in taxonomy order, then any other labels sorted."""
    position = {code: i for i, code in enumerate(CATEGORIES)}
    return sorted(codes, key=lambda code: (position.get(code, len(CATEGORIES)), code))


def category_metrics(y_true: list[str], y_pred: list[str], confidence: list[float]) -> dict:
    """Accuracy, macro F1, per-category precision and recall, and a confidence table.

    Every ticket counts. ``macro_f1`` averages F1 over the categories present
    in ``y_true``; a category never predicted has F1 0. A precision with no
    predictions, or a recall with no true tickets, is ``None``. Each
    confidence row gives the share of all tickets at or above the threshold
    (``coverage``) and the accuracy among them.
    """
    if not len(y_true) == len(y_pred) == len(confidence):
        raise ValueError(f"got {len(y_true)} true labels, {len(y_pred)} predictions "
                         f"and {len(confidence)} confidences")
    hits = [t == p for t, p in zip(y_true, y_pred)]
    per_category = {}
    f1_scores = []
    for code in _taxonomy_order(set(y_true) | set(y_pred)):
        n_true = sum(t == code for t in y_true)
        n_predicted = sum(p == code for p in y_pred)
        correct = sum(t == p == code for t, p in zip(y_true, y_pred))
        per_category[code] = {"n": n_true, "predicted": n_predicted, "correct": correct,
                              "precision": _share(correct, n_predicted),
                              "recall": _share(correct, n_true)}
        if n_true:
            f1_scores.append(2 * correct / (n_true + n_predicted))
    table = []
    for threshold in THRESHOLDS:
        covered = [hit for hit, c in zip(hits, confidence) if c >= threshold]
        table.append({"threshold": threshold, "n": len(covered), "correct": sum(covered),
                      "coverage": _share(len(covered), len(hits)),
                      "accuracy": _share(sum(covered), len(covered))})
    return {
        **_accuracy_block(hits),
        "macro_f1": sum(f1_scores) / len(f1_scores) if f1_scores else None,
        "per_category": per_category,
        "confidence_table": table,
    }


def parts_metrics(used: list[set[str]], suggested: list[list[str]],
                  ks: tuple[int, ...] = PARTS_KS) -> dict:
    """How often the first k suggestions hold a part that was used.

    Only tickets with a non-empty ``used`` set count; ``n`` is their number.
    ``any_correct[k]`` is the share of them with at least one used part among
    the first k suggestions. ``precision[k]`` is the mean share of the first k
    suggestion slots that hold a used part, always divided by k. Both are
    ``None`` when no ticket used a part. ``tickets_with_hit`` and
    ``correct_suggestions`` give the counts behind them.
    """
    if len(used) != len(suggested):
        raise ValueError(f"got {len(used)} sets of used parts but "
                         f"{len(suggested)} lists of suggestions")
    if any(k < 1 for k in ks):
        raise ValueError(f"every k must be at least 1, got {tuple(ks)}")
    tickets = [(set(parts), list(offered)) for parts, offered in zip(used, suggested) if parts]
    n = len(tickets)
    hit_counts: dict[int, int] = {}
    correct_counts: dict[int, int] = {}
    for k in ks:
        found = [len(parts & set(offered[:k])) for parts, offered in tickets]
        hit_counts[k] = sum(1 for f in found if f)
        correct_counts[k] = sum(found)
    return {
        "n": n,
        "any_correct": {k: _share(hit_counts[k], n) for k in ks},
        "precision": {k: _share(correct_counts[k], k * n) for k in ks},
        "tickets_with_hit": hit_counts,
        "correct_suggestions": correct_counts,
    }


def _percentile(ordered: list[float], fraction: float) -> float:
    """The value at ``fraction`` of a sorted list, interpolating between neighbours.

    This is the "inclusive" method of ``statistics.quantiles``.
    """
    position = fraction * (len(ordered) - 1)
    below = int(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def bootstrap_interval(hits: list[bool], resamples: int = BOOTSTRAP_RESAMPLES,
                       seed: int = BOOTSTRAP_SEED,
                       level: float = BOOTSTRAP_LEVEL) -> dict | None:
    """The percentile bootstrap interval holding ``level`` of the resampled shares.

    Resamples with replacement from a generator seeded with ``seed``, so the
    same input always gives the same interval. ``None`` when there are no
    values. Raises ``ValueError`` unless ``level`` lies strictly between 0 and 1.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must lie strictly between 0 and 1, got {level}")
    if not hits:
        return None
    values = [1 if hit else 0 for hit in hits]
    generator = random.Random(seed)
    shares = sorted(sum(generator.choices(values, k=len(values))) / len(values)
                    for _ in range(resamples))
    tail = (1 - level) / 2
    return {"low": _percentile(shares, tail), "high": _percentile(shares, 1 - tail)}


# The evaluation run

def _train(rows: list[dict[str, str]], profile: str):
    return train_classifier([to_ticket(row) for row in rows],
                            [row["category"] for row in rows], profile)


def _ranker_rows(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    """Every export row before the first test ticket, labelled or not."""
    return without_planted_instructions(
        [row for row in drop_exact_duplicates(rows) if _number(row) < limit])


def _fitted_parts(row: dict[str, str], catalog: dict[str, Part]) -> tuple[set[str], bool]:
    """Parts used on the ticket, each resolved to its active successor as the ranker does.

    A part that does not resolve stays as written, so it counts as a miss
    instead of dropping the ticket. The flag says whether there was one.
    """
    fitted, unknown = set(), False
    for token in row.get("parts_used", "").split(";"):
        if token.strip():
            active = resolve_active(token, catalog)
            unknown = unknown or active is None
            fitted.add(active or token.strip())
    return fitted, unknown


def _is_status(row: dict[str, str], status: str) -> bool:
    return row.get("status", "").strip().upper() == status


def _parts_report(test: list[dict[str, str]], tickets: list[Ticket],
                  arrival: list[Suggestion], ranker: PartsRanker,
                  catalog: dict[str, Part]) -> dict:
    """Parts measures on closed test tickets, for predicted and for true categories."""
    closed = [i for i, row in enumerate(test) if _is_status(row, "CLOSED")]
    fitted = [_fitted_parts(test[i], catalog) for i in closed]
    used = [parts for parts, _ in fitted]
    predicted = [[p.part_no for p in arrival[i].parts] for i in closed]
    true_category = [[p.part_no for p in suggest_parts(ranker, test[i]["category"],
                                                       tickets[i].product_line, max(PARTS_KS))]
                     for i in closed]
    return {
        "parts": parts_metrics(used, predicted),
        "parts_true_category": parts_metrics(used, true_category),
        "parts_scope": {"closed_test_rows": len(closed),
                        "with_parts": sum(1 for parts in used if parts),
                        "with_unknown_parts": sum(1 for _, unknown in fitted if unknown)},
    }


def _slices(test: list[dict[str, str]], tickets: list[Ticket], hits: list[bool],
            arrival: list[Suggestion]) -> dict:
    def block(keep: Callable[[int], bool]) -> dict:
        return _accuracy_block([hit for i, hit in enumerate(hits) if keep(i)])

    vague = [bool(_VAGUE.search(ticket.description)) for ticket in tickets]
    planted = block(lambda i: tickets[i].planted_instruction)
    planted["flagged"] = sum(1 for ticket, suggestion in zip(tickets, arrival)
                             if ticket.planted_instruction and suggestion.needs_review)
    return {
        "by_country": {country: block(lambda i, country=country: tickets[i].country == country)
                       for country in sorted({ticket.country for ticket in tickets})},
        "open": block(lambda i: _is_status(test[i], "OPEN")),
        "vague": block(lambda i: vague[i]),
        "vague_no_error_code": block(lambda i: vague[i] and not tickets[i].error_code),
        "specific": block(lambda i: not vague[i]),
        "planted": planted,
    }


def _majority_baseline(training_labels: list[str], truth: list[str]) -> dict:
    """Always answer the most common training category; ties go by taxonomy order."""
    counts = Counter(training_labels)
    best = max(_taxonomy_order(counts), key=counts.__getitem__)
    return {"category": best, **_accuracy_block([label == best for label in truth])}


def _pair(row: dict[str, str]) -> tuple[str, str]:
    return row.get("ticket_id", "").strip(), row.get("description", "").strip()


def _earlier_set(rows: list[dict[str, str]], labelled: list[dict[str, str]],
                 path: Path) -> dict:
    """Arrival accuracy on the tickets listed in the earlier prototype's file.

    Tickets are matched on the trimmed (ticket id, description) pair against
    every export row, labelled or not, and keep the export's label. Counts:
    ``in_file`` rows, ``distinct`` pairs, ``repeated_rows`` that repeat an
    earlier pair, ``matched`` pairs found in the export, ``unlabelled``
    matched pairs without a current category, and ``n`` tickets measured.
    The classifier learns from every other labelled row.
    """
    listed, _ = read_rows(path)
    pairs = {_pair(row) for row in listed}
    found = pairs & {_pair(row) for row in drop_exact_duplicates(rows)}
    selected = [row for row in labelled if _pair(row) in pairs]
    result = {"in_file": len(listed), "distinct": len(pairs),
              "repeated_rows": len(listed) - len(pairs), "matched": len(found),
              "unlabelled": len(found - {_pair(row) for row in selected}),
              "n": len(selected), "correct": 0, "accuracy": None}
    if not selected:
        return result
    training = without_planted_instructions([row for row in labelled if _pair(row) not in pairs])
    if len({row["category"] for row in training}) < 2:
        return {**result, "correct": None}
    model = _train(training, "arrival")
    tickets = [to_ticket(row) for row in selected]
    predictions = predict(model, tickets, "arrival")
    hits = [category == row["category"] for (category, _), row in zip(predictions, selected)]
    return {**result, **_accuracy_block(hits)}


def run_evaluation(tickets_path: Path, catalog_path: Path,
                   lena_eval_path: Path | None = None) -> dict:
    """Train on the earlier labelled tickets and measure on the later ones.

    Raises ``ValueError`` when the export holds no labelled ticket, or when the
    training rows hold fewer than two categories.
    """
    rows, _ = read_rows(tickets_path)
    catalog = load_catalog(catalog_path)
    labelled = labelled_rows(rows)
    train, test = time_split(labelled)
    if not test:
        raise ValueError("the ticket file holds no ticket with a current category")
    limit = _number(test[0])
    # A training row that shares a number with a test row may be the same ticket.
    before = [row for row in train if _number(row) < limit]
    if not before:
        raise ValueError(
            "no training ticket has a ticket number below the first test ticket "
            f"{test[0].get('ticket_id', '')!r}; the split needs ticket ids that carry "
            "increasing numbers")
    training = without_planted_instructions(before)
    classifiers = {profile: _train(training, profile) for profile in PROFILES}
    ranker = PartsRanker.build(catalog, _ranker_rows(rows, limit))
    model = TriageModel(classifiers=classifiers, ranker=ranker, metadata={})

    tickets = [to_ticket(row) for row in test]
    truth = [row["category"] for row in test]
    arrival = triage(model, tickets, "arrival", max_parts=max(PARTS_KS))
    onsite = predict(classifiers["onsite"], tickets, "onsite")
    hits = [s.category == label for s, label in zip(arrival, truth)]
    confident = [hit for hit, s in zip(hits, arrival) if s.confidence >= REVIEW_THRESHOLD]

    return {
        "rows_read": len(rows),
        "labelled_rows": len(labelled),
        "train_rows": len(train),
        "test_rows": len(test),
        "first_test_ticket": test[0].get("ticket_id", ""),
        "excluded_from_training": {"planted": len(before) - len(training),
                                   "same_number_as_test": len(train) - len(before)},
        "category": category_metrics(truth, [s.category for s in arrival],
                                     [s.confidence for s in arrival]),
        "onsite": category_metrics(truth, [c for c, _ in onsite], [p for _, p in onsite]),
        "majority_baseline": _majority_baseline([row["category"] for row in training], truth),
        "intervals": {"accuracy": bootstrap_interval(hits),
                      "accuracy_at_review_threshold": bootstrap_interval(confident),
                      "review_threshold": REVIEW_THRESHOLD,
                      "resamples": BOOTSTRAP_RESAMPLES, "level": BOOTSTRAP_LEVEL},
        "slices": _slices(test, tickets, hits, arrival),
        **_parts_report(test, tickets, arrival, ranker, catalog),
        "lena_set": (None if lena_eval_path is None
                     else _earlier_set(rows, labelled, lena_eval_path)),
    }


# Markdown

def _count(n: int) -> str:
    return f"{n:,}"


def _noun(n: int, singular: str, plural: str | None = None) -> str:
    """The count and the noun in the form that agrees with it, as in "1 row" or "2 rows"."""
    return f"{_count(n)} {singular if n == 1 else plural or singular + 's'}"


def _verb(n: int, singular: str, plural: str) -> str:
    return singular if n == 1 else plural


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _of(correct: int, n: int, share: float | None, empty: str = "no rows") -> str:
    """A share with its counts beside it, or ``empty`` when there is nothing to count."""
    if not n or share is None:
        return empty
    return f"{_percent(share)} ({_count(correct)} of {_count(n)})"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _interval(interval: dict | None) -> str:
    if interval is None:
        return "not available, as no ticket falls in it"
    return f"{_percent(interval['low'])} to {_percent(interval['high'])}"


def _summary(report: dict) -> list[str]:
    excluded = report["excluded_from_training"]
    lines = [
        "# Evaluation",
        "",
        f"The export holds {_noun(report['rows_read'], 'row')}. After exact duplicates "
        f"are dropped, {_count(report['labelled_rows'])} of them carry a current category. "
        "These are sorted by ticket number. The models learn from the earliest "
        f"{_noun(report['train_rows'], 'ticket')} and are measured on the latest "
        f"{_noun(report['test_rows'], 'ticket')}, starting at ticket "
        f"{report['first_test_ticket']}. Every test ticket counts in every measure that "
        "applies to it.",
    ]
    planted, same = excluded["planted"], excluded["same_number_as_test"]
    if planted:
        lines += ["", f"{_noun(planted, 'training ticket')} with instruction-like text "
                      f"{_verb(planted, 'was', 'were')} left out of training."]
    if same:
        lines += ["", f"{_noun(same, 'training ticket')} {_verb(same, 'shares', 'share')} a "
                      "ticket number with a test ticket and "
                      f"{_verb(same, 'was', 'were')} left out of training."]
    return lines


def _category_section(report: dict) -> list[str]:
    arrival, onsite, baseline = report["category"], report["onsite"], report["majority_baseline"]
    intervals = report["intervals"]

    def f1(m: dict) -> str:
        return "no rows" if m["macro_f1"] is None else _percent(m["macro_f1"])

    lines = ["", "## Category", "",
             "On arrival the model sees the description, product line, error code and "
             "country. After the visit it also sees the technician notes.", ""]
    lines += _table(("Measure", "On arrival", "After the visit"), [
        ("Accuracy", _of(arrival["correct"], arrival["n"], arrival["accuracy"]),
         _of(onsite["correct"], onsite["n"], onsite["accuracy"])),
        ("Macro F1", f1(arrival), f1(onsite)),
        (f"Always {baseline['category']}, the most common training category",
         *[_of(baseline["correct"], baseline["n"], baseline["accuracy"])] * 2),
    ])
    lines += ["", f"The {round(100 * intervals['level'])}% bootstrap interval "
              f"from {_count(intervals['resamples'])} resamples is "
              f"{_interval(intervals['accuracy'])} for accuracy on arrival, and "
              f"{_interval(intervals['accuracy_at_review_threshold'])} for accuracy on "
              f"arrival among tickets at or above the review threshold of "
              f"{intervals['review_threshold']}."]
    lines += ["", "## Confidence on arrival", "",
              "Coverage is the share of all test tickets whose confidence is at or above "
              "the threshold. Accuracy is measured among those tickets.", ""]
    lines += _table(("Confidence at or above", "Coverage", "Accuracy"), [
        (str(row["threshold"]), _of(row["n"], arrival["n"], row["coverage"]),
         _of(row["correct"], row["n"], row["accuracy"]))
        for row in arrival["confidence_table"]])
    lines += ["", "## Per category on arrival", ""]
    lines += _table(("Category", "Test tickets", "Precision", "Recall"), [
        (code, _count(m["n"]),
         _of(m["correct"], m["predicted"], m["precision"], "no predictions"),
         _of(m["correct"], m["n"], m["recall"], "no tickets"))
        for code, m in arrival["per_category"].items()])
    return lines


def _slices_section(report: dict) -> list[str]:
    slices = report["slices"]
    named = (("Open tickets", "open"), ("Vague descriptions", "vague"),
             ("Vague descriptions without an error code", "vague_no_error_code"),
             ("Specific descriptions", "specific"),
             ("Tickets with instruction-like text", "planted"))
    lines = ["", "## Slices on arrival", ""]
    lines += _table(("Slice", "Test tickets", "Accuracy"), [
        (label, _count(slices[key]["n"]),
         _of(slices[key]["correct"], slices[key]["n"], slices[key]["accuracy"]))
        for label, key in named])
    planted = slices["planted"]
    n, flagged = planted["n"], planted["flagged"]
    if n == 1:
        lines += ["", "The 1 test ticket with instruction-like text was "
                      f"{'' if flagged else 'not '}flagged for review."]
    elif n:
        lines += ["", f"{_count(flagged)} of the {_count(n)} test tickets with "
                      f"instruction-like text {_verb(flagged, 'was', 'were')} flagged for review."]
    lines += ["", "## By country on arrival", ""]
    countries = slices["by_country"]
    if countries:
        lines += _table(("Country", "Test tickets", "Accuracy"), [
            (country or "blank", _count(m["n"]), _of(m["correct"], m["n"], m["accuracy"]))
            for country, m in countries.items()])
    else:
        lines.append("no rows")
    return lines


def _parts_section(report: dict) -> list[str]:
    scope, predicted, true = (report["parts_scope"], report["parts"],
                              report["parts_true_category"])
    lines = ["", "## Parts", "",
             f"Measured on {_noun(predicted['n'], 'closed test ticket')} that used at "
             f"least one part, out of {_noun(scope['closed_test_rows'], 'closed test ticket')}"
             ". A discontinued part counts as its active successor. Precision is "
             "the share of the first k suggestion slots that hold a used part, counted as "
             "k slots per ticket even when fewer parts were suggested. The first "
             "pair of columns takes parts for the predicted category, the second for the "
             "true category."]
    if scope["with_unknown_parts"]:
        lines += ["", f"{_count(scope['with_unknown_parts'])} of these tickets used a part "
                      "that is not in the catalog or has no active successor; such a part "
                      "counts as a miss."]
    lines.append("")
    if not predicted["n"]:
        lines.append("no rows")
        return lines

    def cells(m: dict, k) -> tuple[str, str]:
        # k is an int in the report and a str once the report went through JSON.
        slots = int(k) * m["n"]
        return (_of(m["tickets_with_hit"][k], m["n"], m["any_correct"][k]),
                _of(m["correct_suggestions"][k], slots, m["precision"][k]))

    rows = [(str(k), *cells(predicted, k), *cells(true, k)) for k in predicted["any_correct"]]
    lines += _table(("First k parts", "At least one used, predicted category",
                     "Precision, predicted category", "At least one used, true category",
                     "Precision, true category"), rows)
    return lines


def _earlier_section(report: dict) -> list[str]:
    earlier = report.get("lena_set")
    if earlier is None:
        return []
    repeated, matched, unlabelled = (earlier["repeated_rows"], earlier["matched"],
                                     earlier["unlabelled"])
    text = (f"The file has {_noun(earlier['in_file'], 'row')} and "
            f"{_noun(earlier['distinct'], 'distinct ticket')}, each identified by ticket id "
            "and description. ")
    if repeated:
        text += (f"{_noun(repeated, 'row')} of the file {_verb(repeated, 'repeats', 'repeat')} "
                 f"an earlier row and {_verb(repeated, 'is', 'are')} counted once. ")
    text += (f"Of the distinct tickets, {_count(matched)} {_verb(matched, 'is', 'are')} in the "
             f"export, and {_count(unlabelled)} of those {_verb(unlabelled, 'has', 'have')} no "
             "current category and cannot be measured. A measured ticket keeps the export's "
             "category. The classifier for this set learns from every other labelled ticket, "
             "including later ones.")
    lines = ["", "## The earlier prototype's evaluation set", "", text, ""]
    if earlier["n"] and earlier["accuracy"] is None:
        accuracy = "not measured, fewer than two categories were left to train on"
    else:
        accuracy = _of(earlier["correct"], earlier["n"], earlier["accuracy"])
    lines += _table(("Rows in the file", "Distinct tickets", "Found in the export",
                     "Found without a current category", "Tickets measured",
                     "Accuracy on arrival"),
                    [(_count(earlier["in_file"]), _count(earlier["distinct"]),
                      _count(earlier["matched"]), _count(earlier["unlabelled"]),
                      _count(earlier["n"]), accuracy)])
    return lines


_LIMITS = [
    "",
    "## What these numbers do not cover",
    "",
    "The categories in the export were entered by people, and some are wrong or "
    "inconsistent. Accuracy here is agreement with those labels, so label noise moves it "
    "in both directions.",
    "",
    "Nothing here measures an effect on the first-visit fix rate. That needs a trial with "
    "technicians in the field.",
    "",
    "All tickets come from EMEA. There is no data from outside EMEA, so these numbers say "
    "nothing about other regions.",
]


def render_markdown(report: dict) -> str:
    """The report as Markdown tables, ending with what the numbers do not cover."""
    lines = (_summary(report) + _category_section(report) + _slices_section(report)
             + _parts_section(report) + _earlier_section(report) + _LIMITS)
    return "\n".join(lines) + "\n"
