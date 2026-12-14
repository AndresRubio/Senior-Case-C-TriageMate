import csv
import json
import shutil

import pytest

from triagemate.adapters.cli import main
from triagemate.adapters.model_file import load_model
from triagemate.domain.taxonomy import CATEGORIES


def run(*args):
    return main([str(a) for a in args])


def _dict_rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_predict_writes_three_columns_row_for_row(model_path, tmp_path):
    src = tmp_path / "new.csv"
    src.write_text("country,description,ticket_id,product_line\n"
                   "DE,Lila Tür reagiert nicht auf Besucher,SR-9,Glide S\n"
                   "DE,,SR-9,Orbit 2\n"
                   ",,,\n", encoding="utf-8")
    assert run("predict", src, "--out-dir", tmp_path / "out", "--model", model_path) == 0
    rows = _dict_rows(tmp_path / "out" / "new.predictions.csv")
    assert list(rows[0]) == ["ticket_id", "category", "suggested_parts"]
    assert [r["ticket_id"] for r in rows] == ["SR-9", "SR-9", ""]
    assert all(r["category"] in CATEGORIES for r in rows)
    assert rows[1]["suggested_parts"] == ""
    details = _dict_rows(tmp_path / "out" / "new.details.csv")
    assert "unknown product line" in details[1]["warnings"]


def test_predict_several_files_and_max_parts(model_path, export_path, tmp_path):
    other = tmp_path / "second.csv"
    shutil.copy(export_path, other)
    assert run("predict", export_path, other, "--out-dir", tmp_path / "o",
               "--model", model_path, "--max-parts", 1) == 0
    assert (tmp_path / "o" / "second.predictions.csv").exists()
    rows = _dict_rows(tmp_path / "o" / f"{export_path.stem}.predictions.csv")
    assert all(";" not in r["suggested_parts"] for r in rows)


def test_header_only_and_empty_files(model_path, tmp_path):
    for name, text in (("h.csv", "ticket_id,description\n"), ("z.csv", "")):
        p = tmp_path / name
        p.write_text(text)
        assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path) == 0
        assert (tmp_path / "o" / f"{p.stem}.predictions.csv").read_text().strip() == \
            "ticket_id,category,suggested_parts"


def test_score_line_handles_blank_and_old_labels(model_path, tmp_path, capsys):
    p = tmp_path / "s.csv"
    p.write_text("ticket_id,description,product_line,category\n"
                 "SR-1,Lila Schloss klemmt,Glide S,\n"
                 "SR-2,Lila Schloss klemmt,Glide S,ELECTRONICS\n"
                 "SR-3,Lila Schloss klemmt,Glide S,LOCK\n", encoding="utf-8")
    assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    assert "1 of 3 rows scored" in capsys.readouterr().out


def test_missing_model_gives_clear_error(tmp_path, capsys):
    p = tmp_path / "a.csv"
    p.write_text("ticket_id,description\nSR-1,x\n")
    assert run("predict", p, "--model", tmp_path / "nope.joblib") == 2
    assert "triagemate train" in capsys.readouterr().err


def test_train_then_predict(export_path, catalog_path, tmp_path):
    m = tmp_path / "m.joblib"
    assert run("train", "--tickets", export_path, "--catalog", catalog_path, "--model", m) == 0
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["training_rows"] > 0 and "accuracy" in meta["category"]
    assert run("predict", export_path, "--out-dir", tmp_path / "o", "--model", m) == 0


def test_train_survives_a_broken_evaluation(export_path, catalog_path, tmp_path, monkeypatch):
    monkeypatch.setattr("triagemate.adapters.cli.run_evaluation", lambda *a, **k: 1 / 0)
    m = tmp_path / "m.joblib"
    assert run("train", "--tickets", export_path, "--catalog", catalog_path, "--model", m) == 0
    assert m.exists() and json.loads((tmp_path / "metadata.json").read_text())["category"] is None


def test_train_saves_the_model_before_the_evaluation_starts(export_path, catalog_path, tmp_path,
                                                           monkeypatch):
    m = tmp_path / "m.joblib"
    seen = []

    def evaluation(*args, **kwargs):
        seen.append(load_model(m).metadata)
        raise KeyboardInterrupt

    monkeypatch.setattr("triagemate.adapters.cli.run_evaluation", evaluation)
    with pytest.raises(KeyboardInterrupt):
        run("train", "--tickets", export_path, "--catalog", catalog_path, "--model", m)
    # The file on disk when the evaluation began is a whole model, and it is still there.
    assert len(seen) == 1 and seen[0]["training_rows"] > 0 and "category" not in seen[0]
    assert load_model(m).metadata == seen[0]


def test_same_stem_inputs_do_not_overwrite(model_path, export_path, tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = tmp_path / "a" / "new.csv"
    two = tmp_path / "b" / "new.csv"
    shutil.copy(export_path, one)
    shutil.copy(export_path, two)
    assert run("predict", one, two, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    assert (tmp_path / "o" / "new.predictions.csv").exists()
    assert (tmp_path / "o" / "new-2.predictions.csv").exists()


def test_names_differing_only_by_case_do_not_overwrite(model_path, export_path, tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    one = tmp_path / "a" / "New.csv"; two = tmp_path / "b" / "new.csv"
    shutil.copy(export_path, one); shutil.copy(export_path, two)
    assert run("predict", one, two, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    assert (tmp_path / "o" / "New.predictions.csv").exists()
    assert (tmp_path / "o" / "new-2.predictions.csv").exists()


def test_a_missing_file_does_not_stop_the_others(model_path, export_path, tmp_path, capsys):
    code = run("predict", tmp_path / "nope.csv", export_path, "--out-dir", tmp_path / "o",
               "--model", model_path)
    assert code == 1 and "nope.csv" in capsys.readouterr().err
    assert (tmp_path / "o" / f"{export_path.stem}.predictions.csv").exists()


def test_unused_missing_columns_are_one_line(model_path, tmp_path, capsys):
    p = tmp_path / "a.csv"; p.write_text("ticket_id,description\nSR-1,Lila Schloss klemmt\n")
    assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    out = capsys.readouterr().out
    assert out.count("not needed") == 1 and "created_at' not found" not in out
    assert "warning: column 'product_line' not found" in out


def test_summary_text_for_missing_columns_and_other_warnings(model_path, tmp_path, capsys):
    p = tmp_path / "a.csv"
    p.write_bytes("ticket_id;description;category\nSR-1;Lila T\xfcr pfeift;LOCKING\n"
                  "SR-2;Lila Riegel hakt;LOCKING\n".encode("cp1252"))
    assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"{p}: 2 rows read, 2 rows written, ")
    assert lines[1:6] == [
        "  warning: file is not valid UTF-8; decoded as cp1252",
        "  warning: column 'country' not found",
        "  warning: column 'product_line' not found",
        "  warning: column 'error_code' not found",
        ("  columns not in the file and not needed: created_at, closed_at, status, "
         "technician_notes, resolution_notes, parts_used, labor_minutes"),
    ]
    assert lines[6].startswith("  category accuracy: ") and lines[6].endswith("(2 of 2 rows scored)")
    assert len(lines) == 7


def test_no_accuracy_line_without_a_category_column(model_path, tmp_path, capsys):
    p = tmp_path / "a.csv"
    p.write_text("ticket_id,description\nSR-1,Lila Schloss klemmt\n")
    assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    assert "category accuracy" not in capsys.readouterr().out


def test_onsite_profile_warns_when_technician_notes_are_missing(model_path, tmp_path, capsys):
    p = tmp_path / "a.csv"
    p.write_text("ticket_id,description\nSR-1,Lila Schloss klemmt\n")
    assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    arrival = capsys.readouterr().out
    assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path,
               "--profile", "onsite") == 0
    onsite = capsys.readouterr().out
    assert "warning: column 'technician_notes' not found" not in arrival
    assert "status, technician_notes, resolution_notes" in arrival
    assert "  warning: column 'technician_notes' not found\n" in onsite
    assert "status, resolution_notes" in onsite


def test_one_row_is_singular(model_path, tmp_path, capsys):
    p = tmp_path / "a.csv"
    p.write_text("ticket_id,description,product_line,category,parts_used\n"
                 "SR-1,Lila Schloss klemmt,Glide S,LOCKING,CV-11201\n")
    assert run("predict", p, "--out-dir", tmp_path / "o", "--model", model_path) == 0
    out = capsys.readouterr().out
    assert f"{p}: 1 row read, 1 row written, " in out
    assert "(1 of 1 row scored)" in out and "of 1 row with parts used)" in out
    assert "1 rows" not in out


@pytest.mark.parametrize("missing", ["tickets", "catalog"])
def test_train_names_a_missing_file_in_one_line(export_path, catalog_path, tmp_path, capsys,
                                                missing):
    paths = {"tickets": export_path, "catalog": catalog_path, missing: tmp_path / "nope.csv"}
    m = tmp_path / "m" / "m.joblib"
    assert run("train", "--tickets", paths["tickets"], "--catalog", paths["catalog"],
               "--model", m) == 2
    captured = capsys.readouterr()
    assert captured.err == f"{missing} file not found: {tmp_path / 'nope.csv'}\n"
    assert captured.out == "" and not m.parent.exists()


@pytest.mark.parametrize(("missing", "label"), [("tickets", "tickets"), ("catalog", "catalog"),
                                                ("lena-eval", "earlier evaluation")])
def test_evaluate_names_a_missing_file_in_one_line(export_path, catalog_path, tmp_path, capsys,
                                                   missing, label):
    paths = {"tickets": export_path, "catalog": catalog_path, "lena-eval": export_path,
             missing: tmp_path / "nope.csv"}
    out = tmp_path / "report" / "evaluation.md"
    assert run("evaluate", "--tickets", paths["tickets"], "--catalog", paths["catalog"],
               "--lena-eval", paths["lena-eval"], "--out", out) == 2
    captured = capsys.readouterr()
    assert captured.err == f"{label} file not found: {tmp_path / 'nope.csv'}\n"
    assert captured.out == "" and not out.parent.exists()


def test_a_folder_given_as_a_file_is_named_as_one(catalog_path, tmp_path, capsys):
    assert run("evaluate", "--tickets", tmp_path, "--catalog", catalog_path) == 2
    assert capsys.readouterr().err == f"tickets file is a folder, not a file: {tmp_path}\n"


@pytest.mark.parametrize("value", ["0", "-1", "two", "1.5"])
def test_max_parts_below_one_is_refused(model_path, export_path, tmp_path, capsys, value):
    with pytest.raises(SystemExit) as stopped:
        run("predict", export_path, "--out-dir", tmp_path / "o", "--model", model_path,
            f"--max-parts={value}")
    assert stopped.value.code == 2
    assert f"--max-parts: must be a whole number, 1 or more, got '{value}'" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()
