"""Saving and loading a ``TriageModel`` as one file, and where that file lives."""

import os
from pathlib import Path

import joblib

from triagemate.application.triage import TriageModel

MODEL_PATH_VARIABLE = "TRIAGEMATE_MODEL"
_REPOSITORY = Path(__file__).resolve().parents[3]


def default_model_path() -> Path:
    """The model file named by ``TRIAGEMATE_MODEL``, else ``models/triagemate.joblib``.

    The fallback is relative to the repository this package sits in. An empty
    ``TRIAGEMATE_MODEL`` counts as unset.
    """
    override = os.environ.get(MODEL_PATH_VARIABLE, "")
    return Path(override) if override else _REPOSITORY / "models" / "triagemate.joblib"


DEFAULT_MODEL_PATH: Path = default_model_path()


def save_model(model: TriageModel, path: Path) -> None:
    """Write the model to one file, creating its folder when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path, compress=3)


def load_model(path: Path) -> TriageModel:
    """Read a model written by ``save_model``.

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
    if not isinstance(loaded, TriageModel):
        # A file holding the wrong object is a bad value from the caller's view.
        raise ValueError(  # noqa: TRY004
            f"{path} holds a {type(loaded).__name__}, not a TriageModel")
    return loaded
