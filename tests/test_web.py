import pytest

from triagemate.adapters.web import create_app
from triagemate.domain.taxonomy import CATEGORIES


@pytest.fixture
def client(model):
    return create_app(model).test_client()


H = {"X-Foundry-User": "dana.dispatch", "X-Foundry-Groups": "service-ops"}


def test_health_needs_no_user(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json == {"status": "ok"}


def test_requests_without_header_are_refused(client, monkeypatch):
    monkeypatch.setenv("TRIAGEMATE_DEV_USER", "dev")
    monkeypatch.setenv("APP_ENV", "staging")
    assert client.get("/").status_code == 401
    assert client.get("/?user=lena").status_code == 401
    assert client.post("/api/triage", json={}).status_code == 401


def test_dev_user_only_when_local(model, monkeypatch):
    monkeypatch.setenv("APP_ENV", "local")
    monkeypatch.setenv("TRIAGEMATE_DEV_USER", "dev")
    assert create_app(model).test_client().get("/").status_code == 200


def test_api_returns_suggestion(client):
    r = client.post("/api/triage", headers=H,
                    json={"description": "Lila Tür reagiert nicht auf Besucher",
                          "product_line": "Glide S"})
    assert r.status_code == 200 and r.json["category"] in CATEGORIES
    assert set(r.json) == {"category", "confidence", "needs_review", "parts", "warnings"}


def test_api_tolerates_empty_and_non_json_bodies(client):
    assert client.post("/api/triage", headers=H, json={}).status_code == 200
    assert client.post("/api/triage", headers=H, data="not json").status_code == 400


def test_form_shows_user_and_escapes_input(client):
    r = client.post("/triage", headers=H, data={"description": "<script>x</script>"})
    assert b"dana.dispatch" in r.data and b"<script>x</script>" not in r.data
    assert b"resolution" not in client.get("/", headers=H).data.lower()


def test_request_logs_nothing_and_writes_nothing(client, caplog, tmp_path, monkeypatch):
    cwd = tmp_path / "cwd"
    cwd.mkdir()  # tmp_path itself already holds the fixture CSVs
    monkeypatch.chdir(cwd)
    with caplog.at_level("DEBUG"):
        client.post("/api/triage", headers=H, json={"description": "Lila Tür pfeift"})
    assert caplog.records == [] and list(cwd.iterdir()) == []


def test_internal_error_is_not_logged(model, caplog, monkeypatch):
    app = create_app(model)
    monkeypatch.setattr("triagemate.adapters.web.app.triage", lambda *a, **k: 1 / 0)
    with caplog.at_level("DEBUG"):
        r = app.test_client().post("/api/triage", headers=H, json={"description": "x"})
    assert r.status_code == 500 and caplog.records == []


def test_app_logger_is_switched_off(model, caplog):
    app = create_app(model)
    with caplog.at_level("DEBUG"):
        app.logger.error("Lila message that must go nowhere")
    assert app.logger.disabled and caplog.records == []


def test_internal_error_answers_with_the_apps_own_json(model, monkeypatch):
    app = create_app(model)
    monkeypatch.setattr("triagemate.adapters.web.app.triage", lambda *a, **k: 1 / 0)
    for r in (app.test_client().post("/api/triage", headers=H, json={"description": "x"}),
              app.test_client().post("/triage", headers=H, data={"description": "x"})):
        assert r.status_code == 500 and r.json == {"error": "internal error"}
        assert b"ZeroDivisionError" not in r.data and b"Traceback" not in r.data
