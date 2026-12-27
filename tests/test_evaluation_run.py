"""``evaluate`` called with rows and a catalog held in memory, with no file involved."""

import copy

import pytest
from conftest import _catalog_rows, _export_rows

from triagemate.adapters.evaluation_files import run_evaluation
from triagemate.application.evaluation import evaluate
from triagemate.domain.parts import Part


def _catalog() -> dict[str, Part]:
    return {r["part_no"]: Part(r["part_no"], r["description"], r["part_group"],
                               r["product_family"], r["status"], r["superseded_by"])
            for r in _catalog_rows()}


def test_report_on_rows_in_memory():
    report = evaluate(_export_rows(), _catalog())
    assert (report["rows_read"], report["labelled_rows"]) == (120, 120)
    assert (report["train_rows"], report["test_rows"]) == (96, 24)
    assert report["first_test_ticket"] == "SR-200096"
    assert report["category"]["n"] == 24 and report["onsite"]["n"] == 24
    assert report["category"]["accuracy"] >= 0.9
    # Tickets 99, 109 and 119 of the fixture are open.
    assert report["parts_scope"]["closed_test_rows"] == 21
    assert report["lena_set"] is None


def test_rows_in_memory_give_the_report_the_files_give(export_path, catalog_path):
    assert evaluate(_export_rows(), _catalog()) == run_evaluation(export_path, catalog_path)


def test_rows_read_counts_every_row_given():
    unlabelled = dict(_export_rows()[0], ticket_id="SR-100001", category="")
    report = evaluate([*_export_rows(), unlabelled], _catalog())
    assert (report["rows_read"], report["labelled_rows"]) == (121, 120)


def test_earlier_rows_are_measured_with_the_exports_labels():
    rows = _export_rows()
    listed = [dict(rows[i], category="ACCESS_READER") for i in (3, 4, 5)]
    listed.append(dict(rows[3]))
    listed.append(dict(rows[6], ticket_id="SR-999999"))
    earlier = evaluate(rows, _catalog(), listed)["lena_set"]
    assert (earlier["in_file"], earlier["distinct"], earlier["repeated_rows"]) == (5, 4, 1)
    assert (earlier["matched"], earlier["unlabelled"], earlier["n"]) == (3, 0, 3)
    assert earlier["correct"] == round(earlier["accuracy"] * 3) and earlier["accuracy"] >= 2 / 3


def test_an_empty_earlier_file_is_reported_and_not_measured():
    earlier = evaluate(_export_rows(), _catalog(), [])["lena_set"]
    assert earlier == {"in_file": 0, "distinct": 0, "repeated_rows": 0, "matched": 0,
                       "unlabelled": 0, "n": 0, "correct": 0, "accuracy": None}


def test_rows_and_earlier_rows_are_left_unchanged():
    rows, catalog = _export_rows(), _catalog()
    listed = [dict(rows[3]), dict(rows[4])]
    before = copy.deepcopy((rows, catalog, listed))
    evaluate(rows, catalog, listed)
    assert (rows, catalog, listed) == before


def test_no_row_with_a_current_category_is_an_error():
    rows = [dict(row, category="") for row in _export_rows()]
    with pytest.raises(ValueError, match="no ticket with a current category"):
        evaluate(rows, _catalog())
    with pytest.raises(ValueError, match="no ticket with a current category"):
        evaluate([], _catalog())
