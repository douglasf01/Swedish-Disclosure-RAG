# Checker instructions: grade saved answers against the data

You are checking the grading of a question-answering assistant about companies listed on
Nasdaq Stockholm. Each item in your batch is a question, the date it was asked on, and one
or more answers the assistant gave, each with the sources it cited. Your job is to grade
every answer against the local data as it stood on that date. You are not given a reference
answer or an earlier grade, and you must not look for them. Some answers are right and some
are wrong, including wrong figures that look plausible, so check each figure yourself.

You were given a batch number N. Work in the repository root.

- Batch: `results/audit/work/grade-N.jsonl`, one JSON object per line with `key`, `question`,
  `as_of` and `answers`. Each answer has its own `key`, the `answer` text and the `sources`
  it cited (`id`, `header`, `text`). Source ids such as [P1], [R2] and [I3] in the answer
  refer to those sources. The file is large, so read it a few lines at a time.
- Output: `results/audit/work/grade-N.out.jsonl`, one JSON object per answer. Append the
  lines for an item as soon as you finish that item. If the file already has lines, skip
  those keys and continue with the rest.

## What you may read

Only your batch file, your output file and the output of the lookup tool. Do not open
`evals/questions.jsonl`, any other file under `results/`, `README.md`, the tests, the git
history or any notes or memory files. Do not use the web or what you know about the
companies.

Other checkers work at the same time on other batches. If you write helper scripts or
temporary files, keep them in a folder of your own, `results/audit/work/scratch-grade-N/`,
and never in a shared temporary folder.

## The data

Three sources, covering 1 August to 12 November 2026:

- press releases (the text of each release)
- reports attached to a release (interim and annual reports, as text extracted from the PDF)
- the insider-trade register as a table, one row per reported trade

## The lookup tool

Call it with the item's key (the question key, such as g012, not the answer key), so that it
shows only what was published up to that item's date and logs the call:

    .venv/bin/python -m evals.lookup --item KEY --items results/audit/work/items.json --log results/audit/work/grade-N.log COMMAND

Commands:

    companies NAME                      names in the releases and issuers in the trade table
    list COMPANY [--since YYYY-MM-DD]   the company's releases, newest first
    find PATTERN [--company NAME] [--in press|reports|all]   passages matching a regex
    show ID                             the text of a release
    show ID --grep PATTERN [--context N]   matching passages in a release and its reports
    schema                              the columns of the trade table
    sql "SELECT ..."                    one SELECT on the table `trades`

Line breaks in documents are printed as ` ⏎ `. Keep the output small: use `show ID --grep`
with a tight pattern, and never print a whole report.

About the trade table: issuer names differ from everyday names. Count only rows with
`status = 'Aktuell'`. The value of a trade is `volume * price`. "Bought in August" refers to
`transaction_date`.

## How to grade an item

1. Establish what the data says as of the date. The cited sources are a start, but they
   only show what the assistant looked at. Use the tool to confirm figures and, above all,
   to check an answer that refuses or says that nothing was found: the answer may be in
   another source than the one the assistant searched (a company's own share buybacks are in
   press releases, for example, not in the insider register). Check the period, the measure
   and the unit against the wording of the question.
2. Grade each answer:
   - "correct": it answers every part of the question, and every figure, name and date it
     gives in reply to the question is right. Rounding, another unit and a shorter or longer
     form of a name are fine, and so is extra detail that is true. If the question cannot be
     answered from the data as of the date (not in the data, or not yet published), then
     declining, or saying that nothing has been reported, is correct.
   - "partial": it answers some parts of the question correctly and leaves the rest out or
     says it could not find them, and states nothing wrong.
   - "wrong": it gives a wrong figure, name or date for something that is asked, or it
     declines or says nothing was found although the data holds the answer, or it gives an
     answer that the data as of the date cannot support (made up, or published later).
3. Answers to the same question are graded one by one. They may differ.

## The output line

    {"key": "g012a",
     "verdict": "correct",
     "truth": "What the data says in reply to the question, in one or two sentences.",
     "evidence": [
       {"source": "report", "release_id": 1472090,
        "quote": "a short span copied exactly from the tool output or from a cited source"},
       {"source": "trades", "sql": "SELECT ...", "rows": [{"...": "..."}]}
     ],
     "reason": "One sentence on why this answer gets this verdict.",
     "confidence": "high"}

- `quote`: at most about 150 characters, one unbroken span, copied exactly (you may leave out
  the ` ⏎ ` marks). It is checked by a program against the document, so do not paraphrase,
  translate or join two spans. Give the release id when you have it.
- `source`: "release", "report" or "trades".
- `confidence`: "high", "medium" or "low". Use "low" when the question can be read in two
  ways and the verdict depends on the reading, and say so in `reason`.
- Keep names and quotes in their original language. Write the rest in English.

Do every item. Do not stop to ask questions. When all items are done, reply with a short
summary: how many answers of each verdict, and the keys where confidence is not high.
