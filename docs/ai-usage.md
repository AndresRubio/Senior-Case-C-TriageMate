# AI tool use

## What was delegated

An AI coding assistant did most of the hands-on work. It analysed the ticket export and Lena's prototype, drafted the design spec and the build plan, wrote the code and tests for each build task, ran the evaluation, and drafted the memo and this page. I approved the design and the recommendation, and I decided what goes to Mara.

## How its output was checked

Each early build task went to a separate subagent, then to a reviewer subagent. The riskiest tasks also went to a third subagent that recomputed the results on the real data with its own code. That recomputation reproduced the evaluation numbers with zero mismatches.

To meet the deadline I dropped the reviewer for the command line, the web app and the packaging, and two commits went in before the full test suite had run. Those parts were checked afterwards. Every README command was followed in a fresh clone, the container was built and probed, and a second session verified the result independently. A commit hook now runs the linter and all 211 tests, and each new check was broken once on purpose to confirm it fails.

Five behaviours still have no test that pins them, among them the web app's switched-off logger and the removal of instruction-like tickets from training.

## Where it was wrong

Most of its errors had the same shape: a confident claim drawn from a partial look at the data. Each one below was caught by a recount, an independent check or a real run.

- It reported the earlier evaluation file as "330 of 400 matched" and accuracy over all 400 as 67%. All 400 rows matched, 70 were repeats, and the figure was 83.5%.
- It reported that the export held exactly one ticket with a planted instruction, after searching only for the four phrasings it had written itself. A verification subagent found two more.
- It reported accuracy from an untuned setting and set acceptance targets on the test tickets. Tuning on a validation slice moved the figure from 79.9% to 81.9%.
- It gave 1,051 test tickets with parts, where a recount gave 960.
- It said it would check a reviewer's twelve findings and applied them unchecked.
- Its plan put phrases from the real ticket export into the tests, including one real customer contact line. A scan of the test strings caught them, and that scan is now a test.
- Its first file reader mangled accented characters in a UTF-8 file with one bad byte, and the test in its plan would have passed anyway.
- Its README command for the evaluation wrote over the committed results and deleted two paragraphs added by hand. Following the README found it.
- It broke the Dockerfile while adding one option. All tests passed, and only the container build showed it.

## Time spent

Time spent: [to be filled in by Andres]
