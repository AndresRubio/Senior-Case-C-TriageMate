from dataclasses import replace

import numpy as np
import pytest

from triagemate.adapters.ticket_files import read_rows
from triagemate.application.classifier import PROFILES, _char_min_df, predict, ticket_text, train_classifier
from triagemate.domain.taxonomy import CATEGORIES
from triagemate.domain.ticket import Ticket, to_ticket

T = Ticket("SR-1", "Lila Tür pfeift beim Schließen", "Glide S", "", "DE",
           "Purple door hinge hums at low pitch")


def _fixture_data(export_path):
    rows, _ = read_rows(export_path)
    return [to_ticket(r) for r in rows], [r["category"] for r in rows]


def _word_vocabulary(model):
    return model.named_steps["features"].get_params()["words"].vocabulary_


def test_arrival_text_excludes_technician_notes():
    text = ticket_text(T, "arrival")
    assert "hinge" not in text
    assert "PL_Glide_S" in text and "EC_NONE" in text and "CO_DE" in text

def test_onsite_text_includes_technician_notes():
    assert "Purple door hinge hums at low pitch" in ticket_text(T, "onsite")

def test_learns_fixture_categories(export_path):
    rows, _ = read_rows(export_path)
    tickets = [to_ticket(r) for r in rows]; labels = [r["category"] for r in rows]
    model = train_classifier(tickets[:90], labels[:90])
    out = predict(model, tickets[90:])
    assert all(c in CATEGORIES and 0.0 <= p <= 1.0 for c, p in out)
    assert sum(c == y for (c, _), y in zip(out, labels[90:])) / len(out) >= 0.95

def test_empty_ticket_still_gets_a_category(export_path):
    rows, _ = read_rows(export_path)
    model = train_classifier([to_ticket(r) for r in rows], [r["category"] for r in rows])
    cat, _ = predict(model, [Ticket("", "", "", "", "", "")])[0]
    assert cat in CATEGORIES

def test_unknown_profile_raises():
    with pytest.raises(ValueError):
        ticket_text(T, "leaky")

def test_text_format_and_empty_fields():
    assert PROFILES == ("arrival", "onsite")
    assert ticket_text(T) == "Lila Tür pfeift beim Schließen PL_Glide_S EC_NONE CO_DE"
    assert ticket_text(T, "onsite") == ("Lila Tür pfeift beim Schließen PL_Glide_S EC_NONE CO_DE"
                                        " TN: Purple door hinge hums at low pitch")
    blank = Ticket("", "", "", "", "", "")
    assert ticket_text(blank) == " PL_NONE EC_NONE CO_NONE"
    spaced = Ticket("SR-2", "x", " Swing  Pro ", "E 301", " UK ", "")
    assert ticket_text(spaced) == "x PL_Swing_Pro EC_E_301 CO_UK"

def test_unknown_profile_raises_from_train_and_predict(export_path):
    tickets, labels = _fixture_data(export_path)
    with pytest.raises(ValueError, match="profile"):
        train_classifier(tickets, labels, "leaky")
    model = train_classifier(tickets, labels)
    with pytest.raises(ValueError, match="profile"):
        predict(model, tickets, "leaky")
    with pytest.raises(ValueError, match="profile"):
        predict(model, [], "leaky")

def test_training_is_deterministic(export_path):
    tickets, labels = _fixture_data(export_path)
    first = train_classifier(tickets[:90], labels[:90])
    second = train_classifier(tickets[:90], labels[:90])
    assert np.array_equal(first[-1].coef_, second[-1].coef_)
    assert np.array_equal(first[-1].intercept_, second[-1].intercept_)
    assert predict(first, tickets[90:]) == predict(second, tickets[90:])

def test_confidence_is_the_highest_class_probability(export_path):
    tickets, labels = _fixture_data(export_path)
    model = train_classifier(tickets[:90], labels[:90])
    out = predict(model, tickets[90:])
    proba = model.predict_proba([ticket_text(t) for t in tickets[90:]])
    assert np.allclose(proba.sum(axis=1), 1.0)
    assert len(out) == 30
    for (category, confidence), row in zip(out, proba):
        assert type(category) is str and type(confidence) is float
        assert 0.0 <= confidence <= 1.0
        assert confidence == row.max()
        assert category == model.classes_[row.argmax()]

def test_char_min_df_falls_back_when_no_ngram_is_shared():
    assert _char_min_df(["ab", "cd"]) == 1
    assert _char_min_df(["only one text"]) == 1
    assert _char_min_df([]) == 1
    assert _char_min_df(["door", "floor"]) == 2

def test_smallest_training_set():
    a = Ticket("SR-1", "Tür verriegelt nicht", "Glide S", "E601", "DE", "")
    b = Ticket("SR-2", "Sensor erkennt niemanden", "Swing Pro", "E301", "UK", "")
    model = train_classifier([a, b], ["LOCKING", "SENSOR_SAFETY"])
    assert [c for c, _ in predict(model, [a, b])] == ["LOCKING", "SENSOR_SAFETY"]

def test_predict_on_no_tickets_returns_empty_list(export_path):
    tickets, labels = _fixture_data(export_path)
    assert predict(train_classifier(tickets, labels), []) == []

def test_bad_training_input_raises(export_path):
    tickets, labels = _fixture_data(export_path)
    with pytest.raises(ValueError, match="labels"):
        train_classifier(tickets, labels[:-1])
    with pytest.raises(ValueError, match="two categories"):
        train_classifier(tickets[:5], ["LOCKING"] * 5)
    with pytest.raises(ValueError, match="two categories"):
        train_classifier([], [])

def test_onsite_profile_end_to_end(export_path):
    tickets, labels = _fixture_data(export_path)
    model = train_classifier(tickets[:90], labels[:90], "onsite")
    out = predict(model, tickets[90:], "onsite")
    assert all(c in CATEGORIES and 0.0 <= p <= 1.0 for c, p in out)
    assert sum(c == y for (c, _), y in zip(out, labels[90:])) / len(out) >= 0.95
    assert "misaligned" in _word_vocabulary(model)
    arrival = train_classifier(tickets[:90], labels[:90], "arrival")
    assert "misaligned" not in _word_vocabulary(arrival)

def test_arrival_model_ignores_technician_notes(export_path):
    tickets, labels = _fixture_data(export_path)
    rewritten = [replace(t, technician_notes=f"Encoder {i} replaced, {labels[i]} confirmed")
                 for i, t in enumerate(tickets)]
    plain = train_classifier(tickets[:90], labels[:90])
    noisy = train_classifier(rewritten[:90], labels[:90])
    assert np.array_equal(plain[-1].coef_, noisy[-1].coef_)
    assert np.array_equal(plain[-1].intercept_, noisy[-1].intercept_)
    assert predict(plain, tickets[90:]) == predict(noisy, rewritten[90:])

def test_labels_outside_the_taxonomy_raise(export_path):
    tickets, labels = _fixture_data(export_path)
    assert set(labels) <= set(CATEGORIES)
    a, b = tickets[:2]
    with pytest.raises(ValueError, match=r"not in the taxonomy: 'BOGUS', 'locking'$"):
        train_classifier([a, b], ["BOGUS", "locking"])

def test_non_canonical_spelling_is_rejected(export_path):
    tickets, labels = _fixture_data(export_path)
    lowered = [label.lower() for label in labels]
    with pytest.raises(ValueError, match="'locking', 'other', 'sensor_safety'"):
        train_classifier(tickets, lowered)

def test_unknown_label_message_is_short(export_path):
    tickets, _ = _fixture_data(export_path)
    many = [f"X{i:04d}" for i in range(len(tickets))]
    with pytest.raises(ValueError) as caught:
        train_classifier(tickets, many)
    message = str(caught.value)
    assert "'X0000'" in message and "'X0119'" not in message
    assert message.endswith("and 115 more")

def test_pipeline_uses_the_specified_settings(export_path):
    tickets, labels = _fixture_data(export_path)
    params = train_classifier(tickets, labels).get_params()
    assert [name for name, _ in params["features"].transformer_list] == ["chars", "words"]
    chars, words, classifier = (params["features__chars"], params["features__words"],
                                params["classifier"])
    assert chars.analyzer == "char_wb" and chars.ngram_range == (2, 5)
    assert chars.sublinear_tf is True and chars.min_df == 2
    assert words.analyzer == "word" and words.ngram_range == (1, 2)
    assert words.sublinear_tf is True and words.token_pattern == r"[^\s,.:;()]+"
    assert type(classifier).__name__ == "LogisticRegression"
    assert classifier.alpha == 1.0 and classifier.max_iter == 2000
