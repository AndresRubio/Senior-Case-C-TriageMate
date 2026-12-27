"""Turning an evaluation report into the Markdown tables people read."""

def _count(n: int) -> str:
    return f"{n:,}"


def _noun(n: int, singular: str, plural: str | None = None) -> str:
    """The count and the noun in the form that agrees with it, as in "1 row" or "2 rows"."""
    return f"{_count(n)} {singular if n == 1 else plural or singular + 's'}"


def _verb(n: int, singular: str, plural: str) -> str:
    return singular if n == 1 else plural


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _of(correct: int, n: int, share: float | None, empty: str = "no rows") -> str:
    """A share with its counts beside it, or ``empty`` when there is nothing to count."""
    if not n or share is None:
        return empty
    return f"{_percent(share)} ({_count(correct)} of {_count(n)})"


def _table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _interval(interval: dict | None) -> str:
    if interval is None:
        return "not available, as no ticket falls in it"
    return f"{_percent(interval['low'])} to {_percent(interval['high'])}"


def _summary(report: dict) -> list[str]:
    excluded = report["excluded_from_training"]
    lines = [
        "# Evaluation",
        "",
        (f"The export holds {_noun(report['rows_read'], 'row')}. After exact duplicates "
         f"are dropped, {_count(report['labelled_rows'])} of them carry a current category. "
         "These are sorted by ticket number. The models learn from the earliest "
         f"{_noun(report['train_rows'], 'ticket')} and are measured on the latest "
         f"{_noun(report['test_rows'], 'ticket')}, starting at ticket "
         f"{report['first_test_ticket']}. Every test ticket counts in every measure that "
         "applies to it."),
    ]
    planted, same = excluded["planted"], excluded["same_number_as_test"]
    if planted:
        lines += ["", (f"{_noun(planted, 'training ticket')} with instruction-like text "
                       f"{_verb(planted, 'was', 'were')} left out of training.")]
    if same:
        lines += ["", (f"{_noun(same, 'training ticket')} {_verb(same, 'shares', 'share')} a "
                       "ticket number with a test ticket and "
                       f"{_verb(same, 'was', 'were')} left out of training.")]
    return lines


def _category_section(report: dict) -> list[str]:
    arrival, onsite, baseline = report["category"], report["onsite"], report["majority_baseline"]
    intervals = report["intervals"]

    def f1(m: dict) -> str:
        return "no rows" if m["macro_f1"] is None else _percent(m["macro_f1"])

    lines = ["", "## Category", "",
             ("On arrival the model sees the description, product line, error code and "
              "country. After the visit it also sees the technician notes."), ""]
    lines += _table(("Measure", "On arrival", "After the visit"), [
        ("Accuracy", _of(arrival["correct"], arrival["n"], arrival["accuracy"]),
         _of(onsite["correct"], onsite["n"], onsite["accuracy"])),
        ("Macro F1", f1(arrival), f1(onsite)),
        (f"Always {baseline['category']}, the most common training category",
         *[_of(baseline["correct"], baseline["n"], baseline["accuracy"])] * 2),
    ])
    lines += ["", (f"The {round(100 * intervals['level'])}% bootstrap interval "
               f"from {_count(intervals['resamples'])} resamples is "
               f"{_interval(intervals['accuracy'])} for accuracy on arrival, and "
               f"{_interval(intervals['accuracy_at_review_threshold'])} for accuracy on "
               f"arrival among tickets at or above the review threshold of "
               f"{intervals['review_threshold']}.")]
    lines += ["", "## Confidence on arrival", "",
              ("Coverage is the share of all test tickets whose confidence is at or above "
               "the threshold. Accuracy is measured among those tickets."), ""]
    lines += _table(("Confidence at or above", "Coverage", "Accuracy"), [
        (str(row["threshold"]), _of(row["n"], arrival["n"], row["coverage"]),
         _of(row["correct"], row["n"], row["accuracy"]))
        for row in arrival["confidence_table"]])
    lines += ["", "## Per category on arrival", ""]
    lines += _table(("Category", "Test tickets", "Precision", "Recall"), [
        (code, _count(m["n"]),
         _of(m["correct"], m["predicted"], m["precision"], "no predictions"),
         _of(m["correct"], m["n"], m["recall"], "no tickets"))
        for code, m in arrival["per_category"].items()])
    return lines


def _slices_section(report: dict) -> list[str]:
    slices = report["slices"]
    named = (("Open tickets", "open"), ("Vague descriptions", "vague"),
             ("Vague descriptions without an error code", "vague_no_error_code"),
             ("Specific descriptions", "specific"),
             ("Tickets with instruction-like text", "planted"))
    lines = ["", "## Slices on arrival", ""]
    lines += _table(("Slice", "Test tickets", "Accuracy"), [
        (label, _count(slices[key]["n"]),
         _of(slices[key]["correct"], slices[key]["n"], slices[key]["accuracy"]))
        for label, key in named])
    planted = slices["planted"]
    n, flagged = planted["n"], planted["flagged"]
    if n == 1:
        lines += ["", ("The 1 test ticket with instruction-like text was "
                       f"{'' if flagged else 'not '}flagged for review.")]
    elif n:
        lines += ["", (f"{_count(flagged)} of the {_count(n)} test tickets with "
                       f"instruction-like text {_verb(flagged, 'was', 'were')} flagged for review.")]
    lines += ["", "## By country on arrival", ""]
    countries = slices["by_country"]
    if countries:
        lines += _table(("Country", "Test tickets", "Accuracy"), [
            (country or "blank", _count(m["n"]), _of(m["correct"], m["n"], m["accuracy"]))
            for country, m in countries.items()])
    else:
        lines.append("no rows")
    return lines


def _parts_section(report: dict) -> list[str]:
    scope, predicted, true = (report["parts_scope"], report["parts"],
                              report["parts_true_category"])
    lines = ["", "## Parts", "",
             (f"Measured on {_noun(predicted['n'], 'closed test ticket')} that used at "
              f"least one part, out of {_noun(scope['closed_test_rows'], 'closed test ticket')}"
              ". A discontinued part counts as its active successor. Precision is "
              "the share of the first k suggestion slots that hold a used part, counted as "
              "k slots per ticket even when fewer parts were suggested. The first "
              "pair of columns takes parts for the predicted category, the second for the "
              "true category.")]
    if scope["with_unknown_parts"]:
        lines += ["", (f"{_count(scope['with_unknown_parts'])} of these tickets used a part "
                       "that is not in the catalog or has no active successor; such a part "
                       "counts as a miss.")]
    lines.append("")
    if not predicted["n"]:
        lines.append("no rows")
        return lines

    def cells(m: dict, k) -> tuple[str, str]:
        # k is an int in the report and a str once the report went through JSON.
        slots = int(k) * m["n"]
        return (_of(m["tickets_with_hit"][k], m["n"], m["any_correct"][k]),
                _of(m["correct_suggestions"][k], slots, m["precision"][k]))

    rows = [(str(k), *cells(predicted, k), *cells(true, k)) for k in predicted["any_correct"]]
    lines += _table(("First k parts", "At least one used, predicted category",
                     "Precision, predicted category", "At least one used, true category",
                     "Precision, true category"), rows)
    return lines


def _earlier_section(report: dict) -> list[str]:
    earlier = report.get("lena_set")
    if earlier is None:
        return []
    repeated, matched, unlabelled = (earlier["repeated_rows"], earlier["matched"],
                                     earlier["unlabelled"])
    text = (f"The file has {_noun(earlier['in_file'], 'row')} and "
            f"{_noun(earlier['distinct'], 'distinct ticket')}, each identified by ticket id "
            "and description. ")
    if repeated:
        text += (f"{_noun(repeated, 'row')} of the file {_verb(repeated, 'repeats', 'repeat')} "
                 f"an earlier row and {_verb(repeated, 'is', 'are')} counted once. ")
    text += (f"Of the distinct tickets, {_count(matched)} {_verb(matched, 'is', 'are')} in the "
             f"export, and {_count(unlabelled)} of those {_verb(unlabelled, 'has', 'have')} no "
             "current category and cannot be measured. A measured ticket keeps the export's "
             "category. The classifier for this set learns from every other labelled ticket, "
             "including later ones.")
    lines = ["", "## The earlier prototype's evaluation set", "", text, ""]
    if earlier["n"] and earlier["accuracy"] is None:
        accuracy = "not measured, fewer than two categories were left to train on"
    else:
        accuracy = _of(earlier["correct"], earlier["n"], earlier["accuracy"])
    lines += _table(("Rows in the file", "Distinct tickets", "Found in the export",
                     "Found without a current category", "Tickets measured",
                     "Accuracy on arrival"),
                    [(_count(earlier["in_file"]), _count(earlier["distinct"]),
                      _count(earlier["matched"]), _count(earlier["unlabelled"]),
                      _count(earlier["n"]), accuracy)])
    return lines


_LIMITS = [
    "",
    "## What these numbers do not cover",
    "",
    ("The categories in the export were entered by people, and some are wrong or "
     "inconsistent. Accuracy here is agreement with those labels, so label noise moves it "
     "in both directions."),
    "",
    ("Nothing here measures an effect on the first-visit fix rate. That needs a trial with "
     "technicians in the field."),
    "",
    ("All tickets come from EMEA. There is no data from outside EMEA, so these numbers say "
     "nothing about other regions."),
]


def render_markdown(report: dict) -> str:
    """The report as Markdown tables, ending with what the numbers do not cover."""
    lines = (_summary(report) + _category_section(report) + _slices_section(report)
             + _parts_section(report) + _earlier_section(report) + _LIMITS)
    return "\n".join(lines) + "\n"
