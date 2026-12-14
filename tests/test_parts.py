import csv
import math

import pytest

from triagemate.adapters.catalog_file import load_catalog
from triagemate.adapters.ticket_files import read_rows
from triagemate.domain.parts import PartsRanker, PartSuggestion, family_of, resolve_active

HEADER = ("part_no", "description", "part_group", "product_family", "status",
          "superseded_by", "unit_price_eur")


def _write_catalog(path, rows, header=HEADER):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def _part(part_no, status="ACTIVE", successor="", group="LOCKING", family="Glide"):
    return (part_no, f"Part {part_no}", group, family, status, successor, "10.00")


def test_superseded_chain_ends_on_active(catalog_path):
    cat = load_catalog(catalog_path)
    assert resolve_active("CV-00001", cat) == "CV-00003"
    assert resolve_active("CV-00003", cat) == "CV-00003"
    assert resolve_active("CV-99999", cat) is None

def test_family_of():
    fams = ("Glide", "Swing")
    assert family_of("Glide S", fams) == "Glide"
    assert family_of("  glide m ", fams) == "Glide"
    assert family_of("Orbit 2", fams) is None and family_of("", fams) is None

def test_suggestions_are_valid_and_ranked(catalog_path, export_path):
    cat = load_catalog(catalog_path); rows, _ = read_rows(export_path)
    ranker = PartsRanker.build(cat, rows)
    out = ranker.suggest("SENSOR_SAFETY", "Glide S", max_parts=3)
    assert len(out) == 3      # the fixture cell holds four active parts
    for s in out:
        p = cat[s.part_no]
        assert p.status == "ACTIVE" and p.product_family == "Glide" and p.part_group == "SENSOR_SAFETY"
    assert [s.share for s in out] == sorted((s.share for s in out), reverse=True)

def test_no_parts_for_other_or_unknown_family(catalog_path, export_path):
    ranker = PartsRanker.build(load_catalog(catalog_path), read_rows(export_path)[0])
    assert ranker.suggest("OTHER", "Glide S") == []
    assert ranker.suggest("LOCKING", "Orbit 2") == []
    assert ranker.suggest("LOCKING", "Glide S", max_parts=0) == []

def test_discontinued_use_counts_for_its_successor(catalog_path):
    cat = load_catalog(catalog_path)
    rows = [{"parts_used": "CV-00001"}] * 5
    top = PartsRanker.build(cat, rows).suggest("SENSOR_SAFETY", "Glide S", 1)[0]
    assert top.part_no == "CV-00003"


def test_cycles_and_dead_ends_resolve_to_none(tmp_path):
    cat = load_catalog(_write_catalog(tmp_path / "c.csv", [
        _part("CV-A1", "DISCONTINUED", "CV-A2"),
        _part("CV-A2", "DISCONTINUED", "CV-A1"),
        _part("CV-S1", "DISCONTINUED", "CV-S1"),
        _part("CV-D1", "DISCONTINUED", "CV-D2"),
        _part("CV-D2", "DISCONTINUED", ""),
        _part("CV-U1", "DISCONTINUED", "CV-NOWHERE"),
    ]))
    for part_no in ("CV-A1", "CV-A2", "CV-S1", "CV-D1", "CV-D2", "CV-U1"):
        assert resolve_active(part_no, cat) is None

def test_part_numbers_match_case_insensitively(catalog_path):
    cat = load_catalog(catalog_path)
    assert resolve_active("  cv-00001 ", cat) == "CV-00003"
    assert resolve_active("", cat) is None

def test_missing_catalog_column_is_named(tmp_path):
    header = tuple(c for c in HEADER if c != "superseded_by")
    path = _write_catalog(tmp_path / "c.csv", [("CV-1", "x", "LOCKING", "Glide", "ACTIVE", "1")],
                          header=header)
    with pytest.raises(ValueError, match="superseded_by"):
        load_catalog(path)

def test_catalog_reads_quoted_descriptions_with_commas(catalog_path):
    cat = load_catalog(catalog_path)
    assert cat["CV-11101"].description == "Safety sensor, Glide series, variant A"
    assert cat["CV-00002"].superseded_by == "CV-00003"
    assert cat["CV-00003"].superseded_by == ""

def test_catalog_tolerates_whitespace_case_and_extra_columns(tmp_path):
    path = tmp_path / "c.csv"
    path.write_text(
        "﻿ Part_No , description,part_group,product_family,status,superseded_by,unit_price_eur,note\n"
        ' cv-7 ,"Lock, left",LOCKING , Glide ,active, ,12.00,x\n'
        'CV-7,"Duplicate, ignored",LOCKING,Glide,ACTIVE,,1.00,y\n'
        ' ,"No part number",LOCKING,Glide,ACTIVE,,1.00,z\n'
        'CV-8,"Old lock",LOCKING,Glide,Discontinued, cv-7 ,1.00,z\n',
        encoding="utf-8")
    cat = load_catalog(path)
    assert sorted(cat) == ["CV-7", "CV-8"]
    p = cat["CV-7"]
    assert (p.part_no, p.description, p.part_group, p.product_family, p.status,
            p.superseded_by) == ("CV-7", "Lock, left", "LOCKING", "Glide", "ACTIVE", "")
    assert cat["CV-8"].status == "DISCONTINUED"
    assert resolve_active("CV-8", cat) == "CV-7"

def test_duplicated_blank_and_unknown_tokens(catalog_path):
    cat = load_catalog(catalog_path)
    rows = [{"parts_used": " CV-11102 ; ;cv-11102;;CV-99999"},
            {"parts_used": "CV-11103"},
            {"parts_used": ""},
            {"ticket_id": "SR-1"}]
    out = PartsRanker.build(cat, rows).suggest("SENSOR_SAFETY", "Glide S", 10)
    assert [(s.part_no, s.share) for s in out] == [
        ("CV-11102", pytest.approx(2 / 3)), ("CV-11103", pytest.approx(1 / 3)),
        ("CV-00003", 0.0), ("CV-11101", 0.0)]

def test_only_unknown_parts_leave_cell_unused(catalog_path):
    cat = load_catalog(catalog_path)
    out = PartsRanker.build(cat, [{"parts_used": "CV-99999;XX"}]).suggest(
        "SENSOR_SAFETY", "Glide S", 10)
    assert [s.part_no for s in out] == ["CV-00003", "CV-11101", "CV-11102", "CV-11103"]
    assert all(s.share == 0.0 for s in out)

def test_unused_cell_lists_active_parts_by_number(catalog_path):
    out = PartsRanker.build(load_catalog(catalog_path), []).suggest("LOCKING", "Swing Pro", 5)
    assert out == [PartSuggestion(p, f"Motor lock, Swing series, variant {v}", 0.0)
                   for p, v in (("CV-12201", "A"), ("CV-12202", "B"), ("CV-12203", "C"))]

def test_use_is_credited_to_the_parts_own_cell(catalog_path):
    rows = [{"parts_used": "CV-12102", "category": "OTHER"}]
    ranker = PartsRanker.build(load_catalog(catalog_path), rows)
    assert ranker.suggest("SENSOR_SAFETY", "Swing Pro", 1)[0] == PartSuggestion(
        "CV-12102", "Safety sensor, Swing series, variant B", 1.0)

def test_shares_sum_to_one_over_used_cells(catalog_path, export_path):
    ranker = PartsRanker.build(load_catalog(catalog_path), read_rows(export_path)[0])
    for category in ("SENSOR_SAFETY", "LOCKING"):
        for line in ("Glide S", "Swing Pro"):
            out = ranker.suggest(category, line, max_parts=100)
            assert out and all(0.0 <= s.share <= 1.0 for s in out)
            assert math.isclose(sum(s.share for s in out), 1.0)

def test_max_parts_larger_than_cell(catalog_path, export_path):
    ranker = PartsRanker.build(load_catalog(catalog_path), read_rows(export_path)[0])
    assert len(ranker.suggest("SENSOR_SAFETY", "Glide S", max_parts=50)) == 4
    assert len(ranker.suggest("LOCKING", "Swing Pro", max_parts=50)) == 3

def test_every_suggestion_is_active_and_in_its_cell(catalog_path, export_path):
    cat = load_catalog(catalog_path)
    ranker = PartsRanker.build(cat, read_rows(export_path)[0])
    for category in ("SENSOR_SAFETY", "LOCKING", "OTHER"):
        for line, family in (("Glide S", "Glide"), ("Swing Pro", "Swing")):
            for s in ranker.suggest(category, line, max_parts=100):
                p = cat[s.part_no]
                assert p.status == "ACTIVE"
                assert (p.part_group, p.product_family) == (category, family)
                assert s.description == p.description

def test_suggest_returns_empty_for_bad_input(catalog_path, export_path):
    ranker = PartsRanker.build(load_catalog(catalog_path), read_rows(export_path)[0])
    assert ranker.suggest("NOT_A_CODE", "Glide S") == []
    assert ranker.suggest("", "Glide S") == []
    assert ranker.suggest("LOCKING", "") == []
    assert ranker.suggest("LOCKING", "   ") == []
    assert ranker.suggest("LOCKING", "Glide S", max_parts=-1) == []

def test_families_and_default_max_parts(catalog_path, export_path):
    ranker = PartsRanker.build(load_catalog(catalog_path), read_rows(export_path)[0])
    assert ranker.families == ("Glide", "Swing")
    assert len(ranker.suggest("SENSOR_SAFETY", "glide s")) == 3

def test_ties_break_by_part_number_and_order_is_stable(catalog_path):
    cat = load_catalog(catalog_path)
    rows = [{"parts_used": "CV-11103;CV-11101"}, {"parts_used": "CV-00002"}]
    first = PartsRanker.build(cat, rows).suggest("SENSOR_SAFETY", "Glide S", 10)
    again = PartsRanker.build(dict(reversed(cat.items())), list(reversed(rows))).suggest(
        "SENSOR_SAFETY", "Glide S", 10)
    assert [s.part_no for s in first] == ["CV-00003", "CV-11101", "CV-11103", "CV-11102"]
    assert first == again
