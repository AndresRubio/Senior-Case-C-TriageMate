"""The measures: category accuracy, parts hits and a bootstrap interval.

Every ticket counts in every measure that applies to it. A share of nothing
is ``None``, never 0.
"""

import random
from collections.abc import Iterable

from triagemate.domain.taxonomy import CATEGORIES

THRESHOLDS: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9)
PARTS_KS: tuple[int, ...] = (1, 3, 5, 8)
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_LEVEL = 0.95
BOOTSTRAP_SEED = 6


def share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def accuracy_block(hits: list[bool]) -> dict:
    correct = sum(hits)
    return {"n": len(hits), "correct": correct, "accuracy": share(correct, len(hits))}


def taxonomy_order(codes: Iterable[str]) -> list[str]:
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
    for code in taxonomy_order(set(y_true) | set(y_pred)):
        n_true = sum(t == code for t in y_true)
        n_predicted = sum(p == code for p in y_pred)
        correct = sum(t == p == code for t, p in zip(y_true, y_pred))
        per_category[code] = {"n": n_true, "predicted": n_predicted, "correct": correct,
                              "precision": share(correct, n_predicted),
                              "recall": share(correct, n_true)}
        if n_true:
            f1_scores.append(2 * correct / (n_true + n_predicted))
    table = []
    for threshold in THRESHOLDS:
        covered = [hit for hit, c in zip(hits, confidence) if c >= threshold]
        table.append({"threshold": threshold, "n": len(covered), "correct": sum(covered),
                      "coverage": share(len(covered), len(hits)),
                      "accuracy": share(sum(covered), len(covered))})
    return {
        **accuracy_block(hits),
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
        "any_correct": {k: share(hit_counts[k], n) for k in ks},
        "precision": {k: share(correct_counts[k], k * n) for k in ks},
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
