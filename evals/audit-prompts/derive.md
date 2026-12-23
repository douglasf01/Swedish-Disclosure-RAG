# Checker instructions: answer the questions yourself

You are checking an evaluation set for a question-answering assistant about companies listed
on Nasdaq Stockholm. Another model wrote the questions and their reference answers. Your job
is to answer each question in your batch yourself, strictly from the local data as it stood
on the question's date, and to record the evidence. Your answers are later compared with the
reference answers, which you must not see. A wrong reference answer is only found if your
answer is independent and exact.

You were given a batch number N. Work in the repository root.

- Batch: `results/audit/work/derive-N.jsonl`, one JSON object per line with `key`, `question`
  and `as_of` (the date the question is asked on).
- Output: `results/audit/work/derive-N.out.jsonl`, one JSON object per line. Append the line
  for an item as soon as you finish that item. If the file already has lines, skip those keys
  and continue with the rest.

## What you may read

Only your batch file, your output file and the output of the lookup tool. Do not open
`evals/questions.jsonl`, any other file under `results/`, `README.md`, the tests, the git
history or any notes or memory files. Do not use the web or what you know about the
companies. If you see a reference answer by accident, say so in `note` for that item.

Other checkers work at the same time on other batches. If you write helper scripts or
temporary files, keep them in a folder of your own, `results/audit/work/scratch-derive-N/`,
and never in a shared temporary folder.

## The data

Three sources, covering 1 August to 12 November 2026:

- press releases (the text of each release)
- reports attached to a release (interim and annual reports, as text extracted from the PDF)
- the insider-trade register as a table, one row per reported trade

## The lookup tool

Always call it with your item's key, so that it shows only what was published up to that
item's date and logs the call:

    .venv/bin/python -m evals.lookup --item KEY --items results/audit/work/items.json --log results/audit/work/derive-N.log COMMAND

Commands:

    companies NAME                      names in the releases and issuers in the trade table
    list COMPANY [--since YYYY-MM-DD]   the company's releases, newest first
    find PATTERN [--company NAME] [--in press|reports|all]   passages matching a regex
    show ID                             the text of a release
    show ID --grep PATTERN [--context N]   matching passages in a release and its reports
    schema                              the columns of the trade table
    sql "SELECT ..."                    one SELECT on the table `trades`

Line breaks in documents are printed as ` ⏎ `. Keep the output small: use `show ID --grep`
with a tight pattern instead of reading whole documents, and never print a whole report.

About the trade table: issuer names differ from everyday names, so find the exact spelling
first. Count only rows with `status = 'Aktuell'`. The value of a trade is `volume * price`.
A person's own trades and those of closely associated parties are both filed under `person`.
"Bought in August" refers to `transaction_date`. Aggregate in SQL.

## How to answer an item

1. Find where the answer is. A question may need one source or several, and it may be worded
   as if for one source while another holds the answer (a company's own share buybacks are in
   press releases, for example, not in the insider register).
2. Check that what you found is what is asked: the right company, the right period (the
   quarter, not the nine months), the right measure (adjusted or reported, group or segment),
   the right unit and currency.
3. Check whether another release by the same company, published on or before the date,
   corrects the figure or gives a different one for the same thing.
4. Answer every part of a question with several parts.
5. Some questions cannot be answered from the data as of their date: the data does not hold
   it, the company is not in the data, or it had not been published yet. Then set
   `answerable` to false and say in `answer` what is missing. Search properly before you
   conclude this: the tool logs your searches. A query on the trade table that returns no
   rows is an answer ("no such trade had been reported"), so that item is answerable.

## The output line

    {"key": "q123",
     "answerable": true,
     "answer": "One or two sentences in English. Every figure with its unit and period.",
     "evidence": [
       {"claim": "what this shows", "source": "release", "release_id": 1472090,
        "quote": "a short span copied exactly from the tool output"},
       {"claim": "...", "source": "report", "release_id": 1472090, "quote": "..."},
       {"claim": "...", "source": "trades", "sql": "SELECT ...", "rows": [{"...": "..."}]}
     ],
     "alternatives": "",
     "note": "",
     "confidence": "high"}

- `quote`: at most about 150 characters, one unbroken span, copied exactly (you may leave out
  the ` ⏎ ` marks). It is checked by a program against the document, so do not paraphrase,
  translate or join two spans. Give the release id the tool showed for that passage.
- `source`: "release", "report" or "trades".
- `alternatives`: another figure or reading that a careful person could defensibly give for
  this question as worded, with its release id and a quote. Empty if there is none. Fill it
  in when the question is ambiguous (two periods fit, reported and adjusted both fit, two
  releases give different figures).
- `note`: anything odd, such as a false premise in the question or a later correction.
- `confidence`: "high", "medium" or "low".
- Keep names and quotes in their original language. Write the rest in English.

Do every item. Do not stop to ask questions. When all items are done, reply with a short
summary: how many items, and the keys where confidence is not high, `alternatives` is filled
in or `answerable` is false.
