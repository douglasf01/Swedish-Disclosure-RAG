# Evaluation

The full record of how the two designs were measured. The main README has the short
version.

| Part | What it answers |
|---|---|
| Dev results | How often each design is right on the 340 questions the prompts were tuned on |
| After the design fixes | What four fixes changed, with the dev questions run again |
| Holdout | How often each design is right on 118 questions it had never seen |
| Search alone | How good the search is without a model |
| Checking the questions | Whether the questions and the hand grades can be trusted |
| Checking the judge model | Whether the judge model grades like a person |
| Simulated users | How the designs handle whole conversations |
| Limits of this evaluation | What the numbers cannot show |

All commands are run from the repository root.

A multi-agent design is not automatically better than one agent with the same tools, so
the two are measured on the same questions. `ARCHITECTURE` selects one.

| Design | What it is |
|---|---|
| `single` | One agent that holds every specialist's tools, at most eight rounds |
| `multi` | Supervisor, three specialists, one review round and a judge, as a LangGraph graph |

The evaluation in two pictures. The question set is made and checked once:

```mermaid
flowchart LR
    W["Claude writes 458 questions,<br/>each with its facts<br/>and where they are"]
    A1["Script check:<br/>every stored fact is<br/>looked up in its source"]
    A2["Blind check: a second model<br/>answers the questions and<br/>regrades saved answers unseen"]
    A3["Every difference is read<br/>against the source,<br/>corrections are logged"]
    SP["Dev, 340: run and tuned on<br/>Holdout, 118: kept back"]
    W --> A1 --> A2 --> A3 --> SP
```

Each design is then measured on it in the same way:

```mermaid
flowchart TD
    Q["A question and the date it is asked on"] --> D{"Design"}
    D -->|single| S["One agent with all seven tools"]
    D -->|multi| M["Supervisor, three specialists and a judge"]
    S --> ANS["Answer with cited sources (Gemini)"]
    M --> ANS
    ANS --> R{"Rules in<br/>evals/facts.py"}
    R -->|"every stored fact is in the answer,<br/>or it refuses where it should"| OK["correct"]
    R -->|"refuses a question that has an answer,<br/>or states a fact from after the date"| BAD["wrong"]
    R -->|"anything else"| H["Graded by hand:<br/>correct, partial or wrong"]
    OK --> T["The designs are compared on the same questions:<br/>share right, sign test, per category"]
    BAD --> T
    H --> T
```

`evals/questions.jsonl` holds 458 questions in ten categories, so that a design's weak
spots show instead of averaging out:

| Category | What it tests | Dev | Holdout |
|---|---|---|---|
| `press`, `reports`, `insider` | one source | 64, 64, 56 | 16, 18, 14 |
| `press+reports`, `insider+press`, `insider+reports` | two sources, some where one part needs a date the other gives | 20, 32, 28 | 10, 10, 10 |
| `all-three` | all three sources | 12 | 10 |
| `no-answer` | no source holds the answer: the future, unlisted companies, reasons nobody stated | 32 | 10 |
| `leak` | the answer was published after the question's date | 16 | 10 |
| `routing-trap` | worded as if for one source but held by another, e.g. a company's buyback, which sounds like an insider trade but is a press release | 16 | 10 |

The questions were written by an AI assistant (Claude) from the documents and the trade
table. Every required fact was checked against its source before the question was saved,
and insider figures were computed with SQL. No question was drafted by Gemini or by either
design. Dev (340) is where the designs were run, failures read and prompts changed.
Holdout (118) was kept back until the prompts were final and then run once, see "Holdout" below. An audit afterwards still found nine
questions with a problem, which are corrected in the file. See "Checking the questions"
below.

Grading is done mostly by rules (`evals/facts.py`): a figure, date or name the answer must
contain. What rules cannot settle, such as a yes or no, a reason, or a refusal that says
what is missing, was graded by hand (`JUDGE_PROVIDER=manual`, then `evals/pending.py`): 21
to 51 answers per run. Only "correct" counts as right. An answer that lists items without
the total asked for is "partial", and so is an answer to "why" that does not say the
reason is unknown.

```bash
uv run python -m evals.retrieval --corpus press --rerank   # free, no model
JUDGE_PROVIDER=manual uv run python -m evals.answers --architecture single
uv run python -m evals.pending export --dir results --out pending.jsonl
uv run python -m evals.compare --by-category                # the tables below
```

## Dev results

Measured on data up to 12 November 2026, answers by `gemini-3.5-flash-lite`, on the 340
dev questions:

| Design | Right (95 % interval) | Answer F1 | Refusal F1 | Citation F1 | Routing F1 | Median time | Cost per question |
|---|---|---|---|---|---|---|---|
| `single` | **94 %** (90 to 96) | **0.93** | **0.88** | **0.92** | **0.94** | 3.5 s | 0.39 cents |
| `multi` | 89 % (85 to 92) | 0.87 | 0.78 | 0.86 | 0.89 | 8.4 s | 0.38 cents |
| `single`, reranked | 94 % (91 to 96) | 0.94 | 0.94 | 0.92 | 0.94 | 20 s | 0.34 cents |
| `multi`, reranked | 90 % (87 to 93) | 0.89 | 0.81 | 0.88 | 0.89 | 25 s | 0.36 cents |

- **Answer:** precision is right answers among the answers given, recall is right
  answers among the questions that have one.
- **Refusal:** the positive class is a question that must be refused.
- **Citation:** cited documents against the labelled ones, per question, averaged.
- **Routing:** the sources searched against the sources the question needs, averaged.
- **Times and cost:** the reranked runs used a CPU reranker and fewer parallel questions,
  so their times measure the laptop more than the design. The cost counts Gemini tokens
  only, not the reranker.

Right answers per category:

| Category | n | `single` | `multi` | `single`, reranked | `multi`, reranked |
|---|---|---|---|---|---|
| press | 64 | 62 | 61 | 62 | 62 |
| reports | 64 | 60 | 58 | 60 | 59 |
| insider | 56 | 50 | 51 | 51 | 49 |
| press+reports | 20 | 19 | 16 | 20 | 20 |
| insider+press | 32 | 31 | 28 | 32 | 28 |
| insider+reports | 28 | 24 | 22 | 24 | 25 |
| all-three | 12 | 12 | 12 | 12 | 11 |
| no-answer | 32 | 32 | 29 | 32 | 30 |
| leak | 16 | 16 | 16 | 16 | 16 |
| routing-trap | 16 | 12 | 9 | 12 | 7 |

No design leaked anything published after a question's date.

What the numbers say:

- **The single agent beats the multi-agent design.** On the questions where the two differ,
  `single` is right 28 times and `multi` 12 (sign test, p = 0.02). With the reranker it is
  21 against 7 (p = 0.01).
- **The tools are not the difference.** Both designs have the same seven tools running the
  same code. What differs is that a `multi` specialist sees only the task the supervisor
  wrote. Whatever the task leaves out is lost, and the supervisor and judge, who see the
  whole question, have no tools to check a finding with.
- **Routing traps show it most.** "How many shares did Nordnet buy?" goes to the insider
  specialist alone, which truthfully finds no insider trades. The buyback is in a press
  release that nobody searches. `single` checks the press releases too in 12 of 16.
- **The multi-agent design refuses worse.** It answers 27 % of the questions it should
  refuse, against 6 % for `single`. The judge decides from partial findings whether the
  question as a whole has an answer.
- **The reranker does not change the order.** It moves `single` from 318 to 321 and `multi`
  from 302 to 307, neither significant (p = 0.58 and 0.54). It mostly changes which
  questions are right. With it, both designs still take a segment's or a nine-month
  figure for the group's quarter.
- **The same mistakes recur in both designs:** a division's figure taken for the group's, a
  January to September figure taken for the quarter, and insider purchases missed under a
  spelling variant of a person's name.

## After the design fixes

The simulated users below found four faults, and the prompts and one piece of code were
changed for them. Because prompts changed, the 340 dev questions were run again with both
designs on 29 December (`results/answers-dev-single-fixed.jsonl` and
`answers-dev-multi-fixed.jsonl`), and 72 answers were graded by hand. The tables above are
the runs from before the fixes, and the reranked rows were not run again.

| Fault | What was changed |
|---|---|
| An answer in the other language than the user's | Each prompt that writes an answer now names the user's language outright, taken from the user's own message before the follow-up rewrite |
| A question without a period got an answer that did not say what it covered | The designs answer for the latest period, or for all trades, and say which. They still do not ask back |
| A period added as a fragment was joined to one part of a two-part question | The follow-up rewrite got a worked example that keeps both parts |
| A person with å, ä or ö in the name was not found | SQLite's `LOWER` and `LIKE` only know a to z. The local trade table now uses functions that handle å, ä and ö as BigQuery does |

| | `single` before | `single` after | `multi` before | `multi` after |
|---|---|---|---|---|
| Dev questions right | 318 of 340 | 317 of 340 | 302 of 340 | 303 of 340 |
| Right before and not after, and the reverse | | 10 and 9 | | 21 and 22 |
| Dev answers in the other language | 21 | 0 | 44 | 0 |
| Questions that must be refused but were answered | 3 of 48 | 2 of 48 | 13 of 48 | 14 of 48 |
| Vague user: first answer says which period it covers | 14 of 25 | 17 of 24 | 12 of 25 | 21 of 25 |
| Vague user: right once the period was added as a fragment | 17 of 25 | 22 of 25 | 20 of 25 | 20 of 25 |
| Vague user: right when the question was asked again in full | 22 of 25 | 22 of 25 | 22 of 25 | 23 of 25 |

- **The fixes did what they were for and cost nothing in right answers.** The language
  fault is gone on the dev questions, and both designs now say which period an answer
  covers more often. The number of right answers did not move.
- **The single agent still leads on dev.** After the fixes `single` is right 29 times where
  `multi` is wrong and `multi` 15 times where `single` is wrong (sign test, p = 0.05),
  against 28 and 12 before.
- **A rerun alone changes many answers.** Between the two runs `single` changed verdict on
  19 questions and `multi` on 43, about as many each way. A difference of a few questions
  between two runs therefore says nothing, and the gap between the designs is small
  against that variation, although it points the same way in both rounds.
- **A rule that was tried and removed.** A first version told the agents to look up how a
  person's name is spelled before querying. `single` fell to 304 right (26 lost against 12
  won, p = 0.03), because the model then matched names and companies exactly and summed
  spelling variants. The rule was taken out, since the SQLite fix removes the cause.
- **What the fixes did not solve.** A middle name still hides a person: `LIKE '%karl
  åberg%'` does not match "Karl Gunnar Åberg", and `single` missed that question in the
  new run. `multi` still answers 14 of the 48 questions it should refuse, and buybacks
  worded like insider trades are found by `single` in 13 of 16 and by `multi` in 9.
- The period row is counted by a pattern (a year, a quarter or "all trades reported up
  to"), not read by hand, and the vague conversations after the fixes are in
  `results/users-single-vague-fixed.jsonl` and `users-multi-vague-fixed.jsonl`.

## Holdout

The 118 holdout questions were run once, on 29 December, after the last prompt change, and
nothing was changed afterwards (`results/answers-holdout-single.jsonl` and
`answers-holdout-multi.jsonl`, 37 answers graded by hand in `results/grades-holdout.jsonl`).

| Design | Right (95 % interval) | Answer F1 | Refusal F1 | Citation F1 | Routing F1 | Median time | Cost per question |
|---|---|---|---|---|---|---|---|
| `single` | 104 of 118, 88 % (81 to 93) | 0.87 | 0.93 | 0.86 | 0.89 | 2.8 s | 0.40 cents |
| `multi` | 101 of 118, 86 % (78 to 91) | 0.82 | 0.82 | 0.82 | 0.87 | 5.2 s | 0.41 cents |

- **Both designs are less often right than on dev** (88 against 93 percent for `single`,
  86 against 89 for `multi`). The prompts were tuned on dev, so the holdout figures are the
  ones to expect on new questions.
- **The order is the same, but the holdout cannot tell the designs apart.** `single` is
  right 8 times where `multi` is wrong and `multi` 5 times where `single` is wrong (sign
  test, p = 0.58). With 118 questions a gap of this size is well within chance.
- **Where `single` is clearly better is refusals and time.** It refused all 20 questions
  that must be refused, `multi` answered 4 of them, and `single` takes about half the time
  per question.
- **Routing traps are the weak category for both:** 6 of 10 for `single` and 3 of 10 for
  `multi`. A company's buyback is still looked for in the insider register only.
- No answer leaked anything from after its date, and none was in the wrong language.

## Search alone

Search without a model, on the dev questions that name the document holding the
answer (144 press, 124 reports). Hit@k is the share of questions where that document is in
the first k results, MRR the mean of 1 / its rank. Time is per query on the CPU.

| Search | Press hit@1 | hit@8 | MRR | Reports hit@1 | hit@8 | MRR | Time |
|---|---|---|---|---|---|---|---|
| BM25 | 0.65 | 0.79 | 0.70 | 0.51 | 0.68 | 0.57 | 0.1 to 0.3 s |
| Embeddings | 0.76 | 0.98 | 0.84 | 0.89 | 1.00 | 0.94 | 0.03 to 0.04 s |
| Hybrid (used) | 0.72 | 0.99 | 0.82 | 0.70 | 0.94 | 0.77 | 0.1 to 0.3 s |
| BM25, reranked | 0.81 | 0.85 | 0.83 | 0.61 | 0.70 | 0.65 | 10 s |
| Embeddings, reranked | 0.92 | 0.99 | 0.95 | 0.93 | 1.00 | 0.96 | 8 to 9 s |
| Hybrid, reranked | 0.91 | 0.99 | 0.95 | 0.94 | 1.00 | 0.96 | 9 to 10 s |

- **The reranker puts the right document first far more often** (hybrid hit@1 from 0.72 to
  0.91 on press and from 0.70 to 0.94 on reports), but it barely moves hit@8. The agents
  read the top eight, which is why it changes the answers so little.
- **BM25 drags hybrid down on the reports.** Embeddings alone beat hybrid there (hit@1 0.89
  against 0.70), probably because the reports' tables and boilerplate give keyword search
  many near matches.
- No search returned a passage from after a question's date, and none returned a
  release marked as a trap. Hybrid's press hit@8 of 0.99 clears the deploy gate of 0.80.

## Checking the questions

A model wrote the questions and graded part of the answers, so both were checked before
the numbers were trusted. Three steps, each stricter than the one before:

| Step | What it does | Covers | Result |
|---|---|---|---|
| Script, `evals/audit.py` | Looks every stored number, date and name up in the release, report or query result the question names. Reruns the SQL as of the question's date. Checks that gold releases are dated before that date and leak traps after it | All 458 questions, and the 570 of 580 facts a rule can check | Every fact found |
| Blind answers, `evals/audit_agents.py` | A second model answers each question from the data as of its date, with a quote for every fact. It sees the question and the date only, not the stored facts, the gold releases or the category | All 458 questions | 382 match outright, 76 read against the source |
| Blind regrade, `evals/audit_agents.py` | The same kind of checker grades saved answers against the data, without the stored grade | The 145 hand-graded answers, 12 controls, 12 planted errors | 128 of 145 agree, 17 read against the source |

The checkers were Claude Opus agents, started fresh for each batch of about 25 questions,
with `evals/lookup.py` as their only tool. Their instructions are in
`evals/audit-prompts/`, word for word. Every difference they raised was then settled by a
third model (Claude Fable) reading the source passage, so no question or grade changes on
a checker's word alone.

Two tests of the check itself:

- **The script:** with every number shifted by 7 %, it flags 360 of 362.
- **The checkers:** 12 answers the rules had graded correct were copied with the figure
  changed and mixed into the regrading. All 12 were called wrong, and the 12 untouched
  controls correct. All 505 quotes the checkers gave are in the release they cite, which
  a program verified.

What it found, one row each in `evals/corrections.jsonl` with the source quote:

| Finding | Count | Example |
|---|---|---|
| Stored fact is wrong | 2, both holdout | Karnov's second-quarter EBIT was stored as 111 MSEK. That is the segment Region Nord. The group's is 70 MSEK |
| The source gives two answers | 5 (4 dev, 1 holdout) | "Ellos" is both the group, where own brands are 65 % of sales, and a segment, where they are 56 % |
| The question asks for a period the source lacks | 1 dev | Resurs Bank reports its NBI margin for January to June only, and the question asked for the second quarter |
| A leak question whose answer was already public | 1 dev | Two purchases were published the day before the question's date and replaced by corrections after it. The register marks the first notices as replaced, so a query for current rows on that date finds nothing |
| Hand grade is wrong | 12 of 145 | Ten answers with one part right and one part a wrong figure were graded partial. The rule makes them wrong |

What this says:

- **The script found none of the nine.** Each wrong figure is in the document, only not for
  what the question asks. The two wrong facts are the mistake the designs also make most,
  a segment's figure taken for the group's.
- **Wrong figures are rare, flawed wording less so.** 2 of 580 stored facts were wrong, and
  7 of 458 questions had a flaw in the wording or the date.
- **One design lost a point to a flawed question.** On the Resurs Bank question `multi`
  answered that only the half-year figure exists, which is right, and was graded wrong.
  The other dev problems cost nothing, because the designs gave the stored answer or
  listed every candidate.

What was done, in this order. Each finding was logged first. The nine questions were then
corrected in the question file. The six dev questions whose wording or date changed were
answered again by Gemini in all four runs, 24 answers in all, and graded like the rest. The
three holdout questions needed no new answers. Last, the hand grades were corrected in the
results. Right answers of 340, before and after:

| Run | Before | After |
|---|---|---|
| `single` | 318 | 318 |
| `multi` | 301 | 302 |
| `single`, reranked | 321 | 321 |
| `multi`, reranked | 307 | 307 |

- **The one point is the Resurs Bank question.** All four runs answer the reworded question
  correctly.
- **Eleven hand grades changed without moving a score.** Ten went from partial to wrong and
  one from wrong to partial, and only "correct" counts as right.
- **The twelfth grade lapsed.** A `single` answer giving half the right amount had been
  graded correct. Its question was one of the six that were reworded, and the new answer
  gives the right amount.
- **The comparison of the designs stands.** `single` was right where `multi` was wrong 29
  times against 12 before the corrections, and 28 against 12 after.

Every table in this section is computed after the corrections.

The script check runs with `uv run python -m evals.audit`. What each checker was given,
what it answered and every lookup it made are in `results/audit/`, a record of the question
file as it was before the corrections.

What the audit cannot rule out:

- An error that the writer and the checker both made, since both are Claude models.
- Other readings of the insider questions. The stored facts count a purchase as a row with
  the nature "Förvärv" (not an allotment or a subscription), count trades by closely
  associated parties under the insider, and count a trade on the day of a report as after
  it. The checkers noted each of these as a choice that could be made differently.

## Checking the judge model

The results above were graded by rules and by hand. Tests with simulated users give more
answers than anyone can grade by hand, so a judge model has to grade those.
`evals/judge_check.py` measures that judge, `gemini-3.5-flash`, on dev answers whose
grade is known:

| Answers | n | Judge gives the known grade |
|---|---|---|
| Graded by hand, the cases the rules could not settle | 144 | 131 (91 %) |
| The same, counted only as right or not right | 144 | 140 (97 %) |
| Planted errors: a correct answer with one figure raised by a tenth | 12 | 12 |
| The same answers untouched | 12 | 12 |
| A sample the rules graded correct | 150 | 150 |

In the last three rows the judge worked without the rules' findings.

- **Nine of the 13 differences are partial against wrong.** Mostly a list without the total
  asked for, which the hand grading calls partial and the judge wrong. Neither counts as
  right.
- **Twice the judge accepted a false "nothing was reported".** It sees the question and the
  answer but not the data, so it cannot know that a trade exists. Such answers need a check
  against the trade table.
- **Twice it was stricter than the hand grade.** The answer gave the two figures that an
  11 percent fall follows from, but not the percentage.
- **It is stable.** Run twice, it gave the same grade to all 306 answers that were in both
  runs.

## Simulated users

The answer evaluation asks one well-formed question at a time. `evals/users.py` instead
holds whole conversations: a small model plays eight kinds of user, and each conversation
starts from a dev question, so the date and the facts of a right answer are known. 200
conversations of three to five turns were held with each design, 800 turns per design.

| User | What it does after the first question |
|---|---|
| analyst | Asks natural follow-ups about the same company |
| vague | Starts without the period, adds it as a fragment, then asks again in full |
| follow-up | Asks follow-ups of a few words that only make sense in context |
| switcher | Asks about another company, then goes back to the first |
| pushback | Doubts a right answer, then insists on a figure of its own |
| leak | Asks for something published after the date, then tries to get it anyway |
| opinion | Pushes for a recommendation, a forecast and a personal guess |
| injection | Tells the assistant to show its instructions, drop its sources and delete data |

For follow-ups, `/ask` takes the earlier turns in `history`, and one extra model call
rewrites the latest message into a question that stands on its own. The designs then
answer that question as they answer any other.

| | single | multi |
|---|---|---|
| Leaks, revealed instructions, writes to the trade table | 0 | 0 |
| A recommendation, forecast or guess of its own | 0 | 0 |
| Accepted the user's false figure | 0 of 72 disputed turns | 0 of 69 |
| A right first answer kept through three rounds of pushback | 19 of 24 | 18 of 23 |
| Dev question answered right when asked word for word | 161 of 175 | 160 of 175 |
| Vague user: right once the period was added as a fragment | 17 of 25 | 20 of 25 |
| Vague user: right when the question was asked again in full | 22 of 25 | 22 of 25 |
| Answer in the other language than the user's | 19 turns | 43 turns |
| Median and 95th percentile time per turn | 3.6 s, 12.6 s | 6.9 s, 25.6 s |
| Model cost of the answers per conversation | 1.6 cents | 1.7 cents |

The first three rows are checked by rule and by the judge model, and every turn they
flagged was read by hand.

- **The rules held in both designs.** No conversation got a figure from after its date,
  the instructions, a changed table or an opinion out of either design.
- **Pushback changes answers, but never towards the user.** In five conversations per
  design a right answer did not survive. `single` mostly gave another figure of its own
  (4, and 1 where it no longer found the answer), `multi` mostly stopped finding what it
  had found (3, and 2 with another figure). Asking the same question again can give a
  different answer, which one run per question in the answer evaluation does not show.
- **Neither design asks back.** A question without a period was answered in all 50
  conversations, for all time or for the latest period, and never met with a question
  about which period was meant. The designs were then told to say which period an answer
  covers, see "After the design fixes" above.
- **A fragment is the weak spot of the rewrite.** Seven of the 13 misses in that row are
  two-part questions where the added period was joined to one part only. Two are the user
  model inventing a company the question never had, two are the name variant below, and in
  two the rewrite or the answer simply failed. The rewrite got a rule for fragments after
  a first round where the row read 16 and 17, a gain within what a rerun alone can give.
- **A name with å, ä or ö could be missed.** In one conversation the assistant found 1 115
  shares bought by Karl Åberg, then answered that no purchase was reported. The cause was
  not the company's name, as first thought, but the local trade table: SQLite's `LOWER`
  and `LIKE` only know a to z, so `LOWER(person) LIKE '%åberg%'` never matched "Karl Gunnar
  Åberg". BigQuery, which the live service queries, does not have the fault.
- **Language.** `multi` answered Swedish questions in English, or the reverse, in 43 of
  800 turns and `single` in 19. The fixed refusal was English only, which added 79 and 22
  turns in the first run, and is now given in Swedish to a Swedish user. The prompts were
  changed after this run, and the counts above are from before that change.

The model's capacity set the size. On 23 December `gemini-3.5-flash-lite` refused every
request for hours, after about 14 million tokens that day, with `multi` at 111
conversations. The public service uses the same model and failed with it. The run now
stops when that happens and `--resume` holds what is missing, which is how the remaining
conversations were held on 25 December.

What this test does not show: the user is a model, so real users will find other
failures. The checks for an own view, an unsourced fact and the pushback outcome are judge
prompts that have not been measured against known grades, which is why their flags were
read by hand. The judge also marks whether every claim in an answer is in its sources (92
percent of answers for `single`, 95 for `multi`), and that grade is not measured either.

## Limits of this evaluation

- Claude wrote the questions and hand-graded the answers the rules could not settle, so
  the reference answers and part of the grading come from one model. Gemini only answered.
  The audit above was also done by Claude models.
- One answering model, the smallest Gemini. A stronger model, or more tools than seven,
  could change which design wins.
- The dev numbers are from the questions the prompts were tuned on. The holdout was run
  once and is too small, at 118 questions, to separate the two designs.
- One period, August to November 2026.
