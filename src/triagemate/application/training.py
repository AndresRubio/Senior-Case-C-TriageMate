"""Training a ``TriageModel`` from export rows and a catalog."""

from triagemate.application.classifier import PROFILES, train_classifier
from triagemate.application.evaluation.selection import (
    labelled_rows,
    without_planted_instructions,
)
from triagemate.application.triage import TriageModel
from triagemate.domain.parts import Part, PartsRanker
from triagemate.domain.ticket import to_ticket


def train_model(rows: list[dict[str, str]], catalog: dict[str, Part]) -> TriageModel:
    """One classifier per profile and a parts ranker, learnt from the rows.

    The classifiers learn from rows with a current category. The ranker counts
    parts over every row. Rows with instruction-like text are left out of both.
    The metadata holds ``training_rows``, the number the classifiers learnt from.
    Raises ``ValueError`` when those rows hold fewer than two categories.
    """
    training = without_planted_instructions(labelled_rows(rows))
    tickets = [to_ticket(row) for row in training]
    labels = [row["category"] for row in training]
    classifiers = {profile: train_classifier(tickets, labels, profile) for profile in PROFILES}
    return TriageModel(classifiers=classifiers,
                       ranker=PartsRanker.build(catalog, without_planted_instructions(rows)),
                       metadata={"training_rows": len(training)})
