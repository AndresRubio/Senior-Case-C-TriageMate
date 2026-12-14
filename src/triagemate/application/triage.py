"""From tickets to suggestions: a category, its confidence and parts to bring.

``TriageModel`` bundles one fitted classifier per profile with the parts
ranker. ``triage`` predicts the
categories of a batch of tickets in one call, then asks the ranker for parts
ticket by ticket.

A suggestion needs review when the confidence is below ``REVIEW_THRESHOLD`` or
when the ticket carries text that reads like an instruction to a model.
"""

from dataclasses import dataclass, field

from sklearn.pipeline import Pipeline

from triagemate.application.classifier import predict
from triagemate.domain.parts import PartsRanker, PartSuggestion, family_of
from triagemate.domain.ticket import Ticket, has_planted_instruction

REVIEW_THRESHOLD = 0.7
DEFAULT_MAX_PARTS = 3

# The category for tickets that need no parts, whatever the catalog holds.
_NO_PARTS_CATEGORY = "OTHER"

@dataclass
class Suggestion:
    category: str
    confidence: float
    needs_review: bool
    parts: list[PartSuggestion]
    warnings: list[str]


@dataclass
class TriageModel:
    classifiers: dict[str, Pipeline]
    ranker: PartsRanker
    metadata: dict = field(default_factory=dict)


def _classifier(model: TriageModel, profile: str) -> Pipeline:
    """The classifier trained for ``profile``, so no model is used with another profile."""
    if profile not in model.classifiers:
        raise ValueError(f"no classifier for profile {profile!r}; "
                         f"this model has {', '.join(sorted(model.classifiers))}")
    return model.classifiers[profile]


def _is_planted(ticket: Ticket) -> bool:
    """True when the raw text was flagged on reading or the cleaned text still shows it."""
    return (ticket.planted_instruction
            or has_planted_instruction(ticket.description)
            or has_planted_instruction(ticket.technician_notes))


def suggest_parts(ranker: PartsRanker, category: str, product_line: str,
                  max_parts: int = DEFAULT_MAX_PARTS) -> list[PartSuggestion]:
    """The parts to bring for a category and product line; none for ``OTHER``."""
    if category == _NO_PARTS_CATEGORY:
        return []
    return ranker.suggest(category, product_line, max_parts)


def _suggest(ticket: Ticket, category: str, confidence: float, ranker: PartsRanker,
             max_parts: int) -> Suggestion:
    warnings = []
    if not ticket.description.strip():
        warnings.append("empty description")
    if family_of(ticket.product_line, ranker.families) is None:
        warnings.append("unknown product line")
    planted = _is_planted(ticket)
    if planted:
        warnings.append("instruction-like text")
    return Suggestion(
        category=category,
        confidence=float(confidence),
        needs_review=bool(confidence < REVIEW_THRESHOLD or planted),
        parts=suggest_parts(ranker, category, ticket.product_line, max_parts),
        warnings=warnings,
    )


def triage(model: TriageModel, tickets: list[Ticket], profile: str = "arrival",
           max_parts: int = DEFAULT_MAX_PARTS) -> list[Suggestion]:
    """One suggestion per ticket, in the order given.

    Raises ``ValueError`` when the model has no classifier for ``profile``.
    """
    classifier = _classifier(model, profile)
    predictions = predict(classifier, tickets, profile)
    return [_suggest(ticket, category, confidence, model.ranker, max_parts)
            for ticket, (category, confidence) in zip(tickets, predictions, strict=True)]
