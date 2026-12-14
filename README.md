# TriageMate

TriageMate reads a service ticket as it arrives and suggests a fault category and up to three spare parts. It uses only what is known at that moment: the description, the product line, the error code and the country. It suggests and never orders, and it marks every answer it is unsure about for a person to check.

The trained model is committed in `models/`, so a prediction run needs no network and no API key.

## Start here

| To read | File |
|---|---|
| The recommendation for the meeting | [docs/decision-memo.md](docs/decision-memo.md) |
| The measured results | [docs/evaluation.md](docs/evaluation.md) |
| How AI tools were used, and the time spent | [docs/ai-usage.md](docs/ai-usage.md) |
| Why the tool is built this way | [docs/spec.md](docs/spec.md) |
| The build plan, and where the build departed from it | [docs/plan.md](docs/plan.md) |

To run it, follow Setup and then Predict below. The case pack is not part of this repository. The retrain and evaluate commands and some tests expect it in a `materials/` folder beside this one.

The brief leaves several points open. What I assumed for each, and what to change if I guessed wrong, is listed under [Assumptions](#assumptions).

## Setup

Install [uv](https://docs.astral.sh/uv/), then from this folder:

```bash
uv sync
```

## Predict on new ticket files

From this folder:

```bash
uv run --offline triagemate predict path/to/tickets.csv path/to/more.csv
```

From the folder above:

```bash
uv run --project triagemate --offline triagemate predict path/to/tickets.csv --out-dir results
```

Each input file gives two files in `results/` (change the folder with `--out-dir`):

- `<name>.predictions.csv` with the columns `ticket_id`, `category`, `suggested_parts`. Parts are joined with `;`. There is one row per input row, in input order.
- `<name>.details.csv`, which adds `confidence`, `needs_review` and `warnings`.

The run prints a short summary per file. When the file has a `category` column it also prints the accuracy on the rows that carry a known category.

Input must be CSV or tab-separated text with a header row. Comma, semicolon and tab separators are detected, and so are UTF-8, UTF-16 and Windows encodings. Save `.xlsx` files as CSV first. Columns may come in any order, and missing columns are reported and treated as empty.

Other options: `--max-parts 5` changes the number of parts, and `--profile onsite` also reads the technician notes, for use after the visit.

## Assumptions

Each row is something the brief or the data did not settle. The tool is built on the middle column.

| Open point | What the tool assumes | If that is wrong |
|---|---|---|
| Which columns a new file has | The export's columns, found by name in any order. Only `ticket_id`, `description`, `product_line`, `error_code` and `country` are read. | A file without one of those five still runs. The column is reported as missing and treated as empty, which lowers accuracy. |
| What is known when a ticket is triaged | Technician notes are written at the door, so the default does not read them. Resolution notes, parts used, labor time and status are written later and are never read. | `--profile onsite` also reads technician notes, which lifts accuracy on later tickets from 81.9% to 89.9%. |
| Which category list the answers use | The current list of 9 codes. Every row gets one of them, also when the tool is unsure. There is no "unknown" answer. | Rows the tool is unsure about are marked in `<name>.details.csv` under `needs_review`. |
| How a `category` column in a new file is scored | Against the current list, after spelling is normalized. An old label counts when it maps to exactly one current code, and 7 old codes do. Other rows are left out of the printed accuracy, and the line says how many were scored. | The printed accuracy is a convenience. The predictions file is the same either way. |
| How `suggested_parts` is written and scored | Part numbers joined with `;`, as in the export's `parts_used`, most used first. A suggestion counts as right when it shares a part with `parts_used`. | The separator is fixed in `adapters/cli.py`. |
| How many parts to suggest | Three. The category `OTHER` gets none. A product line whose first word is not a known product family gets none, with a warning. | `--max-parts N` changes the number. More parts raise the chance of including the right one and lower the share that are right. |
| Whether `ticket_id` identifies a ticket | It does not. The export holds 45 pairs of different tickets with one id. | Output has one row per input row, in input order, so rows can be matched by position. |
| How tickets are ordered in time | By the number in the ticket id. Dates come in three formats and some are in 2027, so they are not parsed. | Only the evaluation split depends on this. Predictions do not. |
| Which tickets the model learns from | The 7,946 tickets labelled with the current list. Tickets with old labels are left out, because adding them did not change accuracy. | New kinds of fault that appear only in old tickets are not learnt. |
| When a person should check an answer | When confidence is below 0.7, or the text reads like an instruction to an AI system. The 0.7 is my choice: at that level about 71% of tickets pass, with 95% of those right. | The threshold is `REVIEW_THRESHOLD` in `application/triage.py`. It changes the flag and nothing else. |
| What the run needs on the machine | uv and Python 3.12. `uv sync` downloads the libraries once and needs a network connection. After that, `--offline` runs need none. | The model file was written with scikit-learn 1.10.0, which the lock file pins. With another version, retrain first. |
| How Foundry classes the tool | A trained classifier counts as an AI application for the AI Register, and its AI Act class is `minimal`, since it suggests a category to an employee and decides nothing. | Both are for the AI Register review to confirm. `foundry/app.yaml` holds placeholders until then. |

## Retrain

```bash
uv run triagemate train --tickets ../materials/data/service_tickets_emea_2024-01_2026-10.csv --catalog ../materials/data/parts_catalog.csv
```

This writes `models/triagemate.joblib` and `models/metadata.json`. Only load model files that this program wrote, because loading one runs code.

## Evaluate

```bash
uv run triagemate evaluate --tickets ../materials/data/service_tickets_emea_2024-01_2026-10.csv --catalog ../materials/data/parts_catalog.csv --lena-eval ../materials/triagemate/data/eval_set.csv --out results/evaluation.md
```

The current results are in [docs/evaluation.md](docs/evaluation.md). That file is this command's output with two introduction paragraphs added by hand, so write a new run somewhere else, as above, to keep them.

## Run the web app locally

```bash
APP_ENV=local TRIAGEMATE_DEV_USER=dev uv run gunicorn --bind 127.0.0.1:8000 --no-control-socket 'triagemate.adapters.web:create_app()'
```

Open `http://127.0.0.1:8000/`. Outside local mode the app takes the user from the `X-Foundry-User` header and refuses requests without it. The app writes no logs and stores nothing.

With Docker:

```bash
docker compose -f compose.yaml -f compose.local.yaml up --build
```

The container was built and started once with this command, and it answered on port 8000 as a non-root user. The Foundry contract validator passes on the repository.

## Run the tests

```bash
uv run pytest -q
```

Some tests read the case pack in `../materials/` and fail when it is missing. Set `TRIAGEMATE_SKIP_PACK_TESTS=1` to skip them on purpose.

On GitHub, `.github/workflows/check.yml` runs the linter and the tests with that variable set on every push. A second job builds the image, waits for `/health` to answer and checks that the container does not run as root.

`scripts/check_readme.sh` checks the commands in this file. It clones the last commit into a temporary folder and runs the setup, the three predict forms on a small invented ticket file, the tests with the pack tests switched off, and the local web app's health check on port 8000. It stops the server it started.

To have every commit run the linter and the tests first, turn the hook on once per clone:

```bash
git config core.hooksPath .githooks
```

## How the code is laid out

The package in `src/triagemate/` has three folders. Each one may import from the folders listed above it and never from those below, and `tests/test_layers.py` fails when that rule is broken.

| Folder | What it holds |
|---|---|
| `domain/` | What a ticket, a category and a part are: the category list, the ticket fields the model may see, the check for instruction-like text, and the ranking of parts by past use. It reads no file. |
| `application/` | What the tool does: `classifier.py` trains and predicts, `triage.py` turns tickets into suggestions, `training.py` builds a model from export rows, and `evaluation/` selects rows, computes the measures, runs the evaluation and writes its report. It works on rows already in memory. |
| `adapters/` | Where the tool meets the outside: ticket files, the catalog file, the model file, the command line in `cli.py` and the web app in `web/`. |

## What the tool does not do

- It does not order parts or change tickets. Every output is a suggestion.
- It does not tell which of the suggested parts a job needs. A used part is among the top three for about 4 in 10 jobs.
- It classifies vague descriptions poorly, and marks most of them for review.
- It flags ticket text that reads like an instruction to an AI system. The check knows a fixed list of English phrasings and will miss paraphrases and other languages.
- It has no feedback capture yet, and nothing here measures the effect on first-visit fix rate.
- `foundry/app.yaml` carries placeholders for the AI Register entry, the DPIA reference and the support owner. None of them exists yet.
