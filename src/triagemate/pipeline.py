"""From tickets to suggestions: a category, its confidence and parts to bring.

``TriageModel`` bundles one fitted classifier per profile with the parts
ranker, and is saved to and loaded from a single file. ``triage`` predicts the
categories of a batch of tickets in one call, then asks the ranker for parts
ticket by ticket.

A suggestion needs review when the confidence is below ``REVIEW_THRESHOLD`` or
when the ticket carries text that reads like an instruction to a model.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline

from triagemate.classifier import predict
from triagemate.parts import PartsRanker, PartSuggestion, family_of
from triagemate.tickets import Ticket, has_planted_instruction

REVIEW_THRESHOLD = 0.7
DEFAULT_MAX_PARTS = 3
MODEL_PATH_VARIABLE = "TRIAGEMATE_MODEL"

# The category for tickets that need no parts, whatever the catalog holds.
_NO_PARTS_CATEGORY = "OTHER"
_REPOSITORY = Path(__file__).resolve().parents[2]


def default_model_path() -> Path:
    """The model file named by ``TRIAGEMATE_MODEL``, else ``models/triagemate.joblib``.

    The fallback is relative to the repository this package sits in. An empty
    ``TRIAGEMATE_MODEL`` counts as unset.
    """
    override = os.environ.get(MODEL_PATH_VARIABLE, "")
    return Path(override) if override else _REPOSITORY / "models" / "triagemate.joblib"


DEFAULT_MODEL_PATH: Path = default_model_path()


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

    def save(self, path: Path) -> None:
        """Write the model to one file, creating its folder when needed."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @classmethod
    def load(cls, path: Path) -> "TriageModel":
        """Read a model written by ``save``.

        Loading unpickles the file, which runs code stored in it. Only load
        model files this program wrote. Raises ``FileNotFoundError`` when the
        file is missing and ``ValueError`` when it holds something else.
        """
        path = Path(path)
        try:
            loaded = joblib.load(path)
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"no model file at {path}; create one with `uv run triagemate train`"
            ) from error
        if not isinstance(loaded, cls):
            raise ValueError(f"{path} holds a {type(loaded).__name__}, not a TriageModel")
        return loaded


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
