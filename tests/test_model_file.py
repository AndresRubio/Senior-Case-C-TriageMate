"""The model file: writing it, reading it back and finding where it lives.

``tests/test_pipeline.py`` holds the round trip of predictions, the two load
errors and the default path. These tests cover the rest.
"""

from pathlib import Path

import pytest

from triagemate.adapters.model_file import (
    MODEL_PATH_VARIABLE,
    default_model_path,
    load_model,
    save_model,
)
from triagemate.application.classifier import PROFILES
from triagemate.application.triage import TriageModel


def test_everything_in_the_model_survives_the_file(model, tmp_path):
    model.metadata = {"training_rows": 120, "profiles": list(PROFILES), "category": None}
    path = tmp_path / "m.joblib"
    save_model(model, path)
    again = load_model(path)
    assert isinstance(again, TriageModel) and again is not model
    assert again.metadata == model.metadata
    assert tuple(again.classifiers) == PROFILES
    assert again.ranker.families == model.ranker.families
    assert (again.ranker.suggest("LOCKING", "Glide S", 10)
            == model.ranker.suggest("LOCKING", "Glide S", 10))


def test_save_writes_one_file_and_replaces_an_earlier_one(model, tmp_path):
    path = tmp_path / "m.joblib"
    model.metadata = {"run": 1}
    save_model(model, path)
    model.metadata = {"run": 2}
    save_model(model, path)
    assert load_model(path).metadata == {"run": 2}
    assert [p.name for p in tmp_path.iterdir() if p.suffix == ".joblib"] == ["m.joblib"]


def test_paths_given_as_text_are_accepted(model, tmp_path):
    path = tmp_path / "new folder" / "m.joblib"
    save_model(model, str(path))
    assert load_model(str(path)).ranker.families == model.ranker.families


def test_a_file_that_is_no_model_file_is_an_error(tmp_path):
    path = tmp_path / "m.joblib"
    path.write_text("ticket_id,description\n", encoding="utf-8")
    with pytest.raises(Exception, match=r".+"):
        load_model(path)


def test_missing_file_error_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match="missing.joblib"):
        load_model(tmp_path / "missing.joblib")


def test_wrong_object_error_names_the_file_and_what_it_holds(tmp_path):
    import joblib

    path = tmp_path / "list.joblib"
    joblib.dump(["not", "a", "model"], path)
    with pytest.raises(ValueError, match=r"list\.joblib holds a list, not a TriageModel"):
        load_model(path)


def test_default_path_is_read_from_the_environment_on_every_call(monkeypatch):
    assert MODEL_PATH_VARIABLE == "TRIAGEMATE_MODEL"
    monkeypatch.setenv(MODEL_PATH_VARIABLE, "first/model.joblib")
    assert default_model_path() == Path("first/model.joblib")
    monkeypatch.setenv(MODEL_PATH_VARIABLE, "second/model.joblib")
    assert default_model_path() == Path("second/model.joblib")
    monkeypatch.delenv(MODEL_PATH_VARIABLE)
    fallback = default_model_path()
    assert fallback.is_absolute() and fallback.parts[-2:] == ("models", "triagemate.joblib")


def test_the_committed_model_sits_at_the_default_path(monkeypatch):
    monkeypatch.delenv(MODEL_PATH_VARIABLE, raising=False)
    assert default_model_path().is_file()
