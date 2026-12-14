"""Measuring the classifier and the parts suggestions on later tickets.

``evaluate`` trains on the earlier labelled tickets and measures on the
latest. Nothing from a test ticket reaches a model, its parts included, and no
training row may share a ticket number with a test row. None is dropped for
low confidence or missing fields.

The report is a plain dict of JSON values. This module takes rows and a
catalog that are already in memory; it reads and writes no file.
"""

import re
from collections import Counter
from collections.abc import Callable

from triagemate.application.classifier import PROFILES, predict, train_classifier
from triagemate.application.evaluation.metrics import (
    BOOTSTRAP_LEVEL,
    BOOTSTRAP_RESAMPLES,
    PARTS_KS,
    accuracy_block,
    bootstrap_interval,
    category_metrics,
    parts_metrics,
    taxonomy_order,
)
from triagemate.application.evaluation.selection import (
    labelled_rows,
    row_number,
    time_split,
    without_planted_instructions,
)
from triagemate.application.triage import (
    REVIEW_THRESHOLD,
    Suggestion,
    TriageModel,
    suggest_parts,
    triage,
)
from triagemate.domain.parts import Part, PartsRanker, resolve_active
from triagemate.domain.ticket import Ticket, drop_exact_duplicates, to_ticket

VAGUE = (r"details unbekannt|funktioniert nicht|problem mit|defekt$|komisch|out of order|"
         r"details unknown|problem with|not working|faulty|pas de détails|behaves strangely|"
         r"ne fonctionne|problème|hors service")
_VAGUE = re.compile(VAGUE, re.IGNORECASE)


def _train(rows: list[dict[str, str]], profile: str):
    return train_classifier([to_ticket(row) for row in rows],
                            [row["category"] for row in rows], profile)


def _ranker_rows(rows: list[dict[str, str]], limit: int) -> list[dict[str, str]]:
    """Every export row before the first test ticket, labelled or not."""
    return without_planted_instructions(
        [row for row in drop_exact_duplicates(rows) if row_number(row) < limit])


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
        return accuracy_block([hit for i, hit in enumerate(hits) if keep(i)])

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
    best = max(taxonomy_order(counts), key=counts.__getitem__)
    return {"category": best, **accuracy_block([label == best for label in truth])}


def _pair(row: dict[str, str]) -> tuple[str, str]:
    return row.get("ticket_id", "").strip(), row.get("description", "").strip()


def _earlier_set(rows: list[dict[str, str]], labelled: list[dict[str, str]],
                 listed: list[dict[str, str]]) -> dict:
    """Arrival accuracy on the tickets listed in the earlier prototype's file.

    Tickets are matched on the trimmed (ticket id, description) pair against
    every export row, labelled or not, and keep the export's label. Counts:
    ``in_file`` rows, ``distinct`` pairs, ``repeated_rows`` that repeat an
    earlier pair, ``matched`` pairs found in the export, ``unlabelled``
    matched pairs without a current category, and ``n`` tickets measured.
    The classifier learns from every other labelled row.
    """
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
    return {**result, **accuracy_block(hits)}


def evaluate(rows: list[dict[str, str]], catalog: dict[str, Part],
             earlier_rows: list[dict[str, str]] | None = None) -> dict:
    """Train on the earlier labelled tickets and measure on the later ones.

    ``rows`` are the rows of a ticket export and ``earlier_rows`` the rows of
    the earlier prototype's evaluation file, when it is to be measured too.
    Raises ``ValueError`` when the export holds no labelled ticket, or when the
    training rows hold fewer than two categories.
    """
    labelled = labelled_rows(rows)
    train, test = time_split(labelled)
    if not test:
        raise ValueError("the ticket file holds no ticket with a current category")
    limit = row_number(test[0])
    # A training row that shares a number with a test row may be the same ticket.
    before = [row for row in train if row_number(row) < limit]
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
        "lena_set": (None if earlier_rows is None
                     else _earlier_set(rows, labelled, earlier_rows)),
    }
