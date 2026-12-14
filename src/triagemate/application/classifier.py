"""Turning tickets into text and learning their category from it.

A ticket becomes one line of text: the description, then a token for each
structured field. The ``arrival`` profile uses only what is known when the
ticket comes in; ``onsite`` adds the technician notes. A model must be used
with the profile it was trained on.

The model is a logistic regression over character and word TF-IDF features.
Training is deterministic: the same tickets and labels give the same model.
"""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from triagemate.domain.taxonomy import CATEGORIES
from triagemate.domain.ticket import Ticket

PROFILES: tuple[str, ...] = ("arrival", "onsite")

# A word is any run of characters other than whitespace and , . : ; ( ).
_WORD = r"[^\s,.:;()]+"
_CHAR_OPTIONS = {"analyzer": "char_wb", "ngram_range": (2, 5), "sublinear_tf": True}
_WORD_OPTIONS = {"analyzer": "word", "ngram_range": (1, 2), "sublinear_tf": True,
                 "token_pattern": _WORD}
_PREFERRED_CHAR_MIN_DF = 2
_LABELS_SHOWN = 5


def _check_profile(profile: str) -> None:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected one of {PROFILES}")


def _check_labels(labels: list[str]) -> None:
    """Raise when a label is not a current code, naming the first few in sorted order."""
    unknown = sorted(set(labels) - set(CATEGORIES), key=repr)
    if not unknown:
        return
    message = "labels not in the taxonomy: " + ", ".join(map(repr, unknown[:_LABELS_SHOWN]))
    if len(unknown) > _LABELS_SHOWN:
        message += f" and {len(unknown) - _LABELS_SHOWN} more"
    raise ValueError(message)


def _field_token(prefix: str, value: str) -> str:
    """Return ``PREFIX_value`` with whitespace runs as ``_``, or ``PREFIX_NONE`` when empty."""
    return f"{prefix}_{'_'.join(value.split()) or 'NONE'}"


def ticket_text(ticket: Ticket, profile: str = "arrival") -> str:
    """Return the text the model sees for ``ticket`` under ``profile``."""
    _check_profile(profile)
    text = (f"{ticket.description} {_field_token('PL', ticket.product_line)} "
            f"{_field_token('EC', ticket.error_code)} {_field_token('CO', ticket.country)}")
    if profile == "onsite":
        text += f" TN: {ticket.technician_notes}"
    return text


def _char_min_df(texts: list[str]) -> int:
    """Return 2 when some character n-gram occurs in two texts, else 1.

    With ``min_df=2`` the character vectorizer keeps only n-grams found in at
    least two texts, and fails when there are none. This checks for that case
    with the vectorizer's own analyzer, so training never has to catch the
    failure. It returns as soon as one shared n-gram is found.
    """
    analyze = TfidfVectorizer(**_CHAR_OPTIONS).build_analyzer()
    seen: set[str] = set()
    for text in texts:
        grams = set(analyze(text))
        if not grams.isdisjoint(seen):
            return _PREFERRED_CHAR_MIN_DF
        seen |= grams
    return 1


def _build_pipeline(char_min_df: int) -> Pipeline:
    features = FeatureUnion([
        ("chars", TfidfVectorizer(**_CHAR_OPTIONS, min_df=char_min_df)),
        ("words", TfidfVectorizer(**_WORD_OPTIONS)),
    ])
    return Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(alpha=1.0, max_iter=2000)),
    ])


def train_classifier(tickets: list[Ticket], labels: list[str],
                     profile: str = "arrival") -> Pipeline:
    """Fit a model that predicts ``labels`` from ``tickets`` under ``profile``.

    Labels must already be current codes from ``CATEGORIES``; map old or
    variant spellings before training. Raises ``ValueError`` for an unknown
    profile, for a different number of tickets and labels, for a label that is
    not a current code, and when the labels hold fewer than two categories.
    """
    _check_profile(profile)
    if len(tickets) != len(labels):
        raise ValueError(f"got {len(tickets)} tickets but {len(labels)} labels")
    _check_labels(labels)
    found = len(set(labels))
    if found < 2:
        raise ValueError(f"training needs tickets from at least two categories, got {found}")
    texts = [ticket_text(ticket, profile) for ticket in tickets]
    return _build_pipeline(_char_min_df(texts)).fit(texts, labels)


def predict(model: Pipeline, tickets: list[Ticket],
            profile: str = "arrival") -> list[tuple[str, float]]:
    """Return the most likely category and its probability for each ticket."""
    _check_profile(profile)
    if not tickets:
        return []
    probabilities = model.predict_proba([ticket_text(ticket, profile) for ticket in tickets])
    best = probabilities.argmax(axis=1)
    return [(str(model.classes_[index]), float(row[index]))
            for index, row in zip(best, probabilities)]
