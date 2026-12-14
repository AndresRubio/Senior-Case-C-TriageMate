"""A suggest-only web app: a form for people and a JSON route for programs.

The user comes from the ``X-Foundry-User`` header that Foundry sets in front
of the app. Only when ``APP_ENV`` is ``local`` does ``TRIAGEMATE_DEV_USER``
stand in for it. The app logs nothing and writes nothing to disk; an internal
error answers 500 without a trace.
"""

import os

from flask import Flask, g, jsonify, render_template, request
from werkzeug.exceptions import HTTPException

from triagemate.adapters.model_file import default_model_path, load_model
from triagemate.application.triage import Suggestion, TriageModel, triage
from triagemate.domain.ticket import Ticket, clean_text, has_planted_instruction

FIELDS = ("ticket_id", "product_line", "error_code", "country", "description")
MAX_FIELD_LENGTH = 20_000
USER_HEADER = "X-Foundry-User"
GROUPS_HEADER = "X-Foundry-Groups"
PARTS_NOTE = ("These are the parts most often used for this kind of fault on this product. "
              "The tool cannot tell which one this job needs.")
_OPEN_PATHS = frozenset({"/health"})


def _text(value: object) -> str:
    """A field value as text, capped; values that are not text or a number count as empty."""
    if isinstance(value, str):
        text = value
    elif isinstance(value, (int, float)):
        text = str(value)
    else:
        text = ""
    return text[:MAX_FIELD_LENGTH]


def _fields(source) -> dict[str, str]:
    return {name: _text(source.get(name)) for name in FIELDS}


def _ticket(fields: dict[str, str]) -> Ticket:
    """A ticket from the arrival fields; the web app never takes technician notes."""
    description = fields["description"]
    return Ticket(
        ticket_id=fields["ticket_id"].strip(),
        description=clean_text(description),
        product_line=fields["product_line"].strip(),
        error_code=fields["error_code"].strip(),
        country=fields["country"].strip(),
        technician_notes="",
        planted_instruction=has_planted_instruction(description),
    )


def _as_dict(suggestion: Suggestion) -> dict:
    return {
        "category": suggestion.category,
        "confidence": suggestion.confidence,
        "needs_review": suggestion.needs_review,
        "parts": [{"part_no": p.part_no, "description": p.description, "share": p.share}
                  for p in suggestion.parts],
        "warnings": list(suggestion.warnings),
    }


def _current_user() -> str:
    if os.environ.get("APP_ENV") == "local":
        return os.environ.get("TRIAGEMATE_DEV_USER", "").strip()
    return request.headers.get(USER_HEADER, "").strip()


def _current_groups() -> list[str]:
    raw = request.headers.get(GROUPS_HEADER, "")
    return [group.strip() for group in raw.split(",") if group.strip()]


def create_app(model: TriageModel | None = None) -> Flask:
    """The Flask app; with no model it loads the default model file once."""
    if model is None:
        model = load_model(default_model_path())

    app = Flask(__name__)
    app.logger.disabled = True

    def suggest(fields: dict[str, str]) -> Suggestion:
        return triage(model, [_ticket(fields)])[0]

    @app.before_request
    def require_user():
        if request.path in _OPEN_PATHS:
            return None
        user = _current_user()
        if not user:
            return jsonify({"error": "no user"}), 401
        g.user = user
        g.groups = _current_groups()
        return None

    @app.errorhandler(Exception)
    def internal_error(error: Exception):
        if isinstance(error, HTTPException):
            return error
        return jsonify({"error": "internal error"}), 500

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    def page(fields: dict[str, str], result: Suggestion | None = None):
        return render_template("index.html", user=g.user, groups=g.groups, fields=fields,
                               result=result, parts_note=PARTS_NOTE)

    @app.get("/")
    def form():
        return page(dict.fromkeys(FIELDS, ""))

    @app.post("/triage")
    def triage_form():
        fields = _fields(request.form)
        return page(fields, suggest(fields))

    @app.post("/api/triage")
    def triage_api():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            return jsonify({"error": "expected a JSON object"}), 400
        return jsonify(_as_dict(suggest(_fields(body))))

    return app
