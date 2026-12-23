# Audit of the questions and grades, 23 December 2026

The method and the findings are in the main README under "Checking the questions". The
corrections are in `evals/corrections.jsonl`. This folder is the record of the audit as it
ran, on the question file and the results as they were before the corrections.

| File | What it holds |
|---|---|
| `script-check.jsonl` | Output of `evals/audit.py`, one line per question. Rerun after the corrections |
| `keys.json` | Which opaque key (q001, g001a) stood for which question or answer, and which answers were planted errors or controls |
| `derive.jsonl` | Each question's stored facts next to the blind checker's answer, with what differed |
| `grades-check.jsonl` | Each stored grade next to the blind checker's grade |
| `work/derive-N.jsonl`, `work/grade-N.jsonl` | What checker N was given |
| `work/*.out.jsonl` | What it answered |
| `work/*.log` | Every lookup it made |
| `work/items.json` | The date each key was limited to |

Two things to know when reading it:

- **Two rounds.** Batches derive-1 to derive-10 and grade-1 to grade-4 ran first, on the
  holdout, the dev questions some run had missed, and controls. One control turned out to
  be a flawed question, so derive-11 to derive-22 then covered the rest of the dev set.
- **Some first-round logs are mixed.** The checkers of batches 3, 5, 7 and 9 shared a
  temporary folder and overwrote each other's helper scripts, so some lookups are in
  another batch's log. Every log line carries its key in the field `item`. The answers were
  not affected: each output file holds exactly its own keys, once each. For the second
  round each checker got its own folder, and the paragraph about that in
  `evals/audit-prompts/` was added then.
