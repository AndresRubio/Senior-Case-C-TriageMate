# Coding standards

These are the rules a reviewer has to hold, because no check can. Everything else is enforced: `ruff check .` covers style, printing and logging, and the tests cover the layering, the standard-library rule for `domain/` and the scan for export text.

## A module never depends on the wording of another module's messages

A message is written for a person and may be reworded at any time. When code needs a fact that another module knows, that module returns it as data. `read_rows` lists the columns a file lacks in `ReadReport.missing_columns`, and the command line builds its own lines from that list. In review, look for a comparison, a search or a pattern applied to a warning or an error text from somewhere else.

## A figure in a document names where it comes from

Every number in the README, the memo and the other documents can be traced to a command, a file or a line of a report, and the sentence or its section says which. A figure from an evaluation run comes from `docs/evaluation.md`. In review, ask of each new or changed number where a reader would look it up, and check that it still matches.

## A claim of "none found" names the search behind it

A sentence that says something does not occur states what was searched and how: which files, which pattern, which command. "No export text in the repository" is backed by the scan in `tests/test_pack.py`, and the sentence should say so. Without the search, the claim only records that nobody looked hard.
