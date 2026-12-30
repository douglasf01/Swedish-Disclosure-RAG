# Evaluation

The full record of how the two designs were measured. The main README has the short
version.

| Part | What it answers |
|---|---|
| Which model answers | Why the answers are by a stand-in for the service's model |
| Dev results | How often each design is right on the 340 questions the prompts were tuned on |
| Reranking | Whether a reranker in front of the agents changes the answers |
| Holdout | How often each design is right on 118 questions kept back from the tuning |
| Search alone | How good the search is without a model |
| The knowledge graph | Whether a graph of the relations between the sources changes the answers |
| Checking the questions | Whether the questions can be trusted |
| Checking the grading | Whether the rules, the hand grades and the judge model can be trusted |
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
    S --> ANS["Answer with cited sources<br/>(Claude Haiku 5.5, thinking off)"]
    M --> ANS
    ANS --> R{"Rules in<br/>evals/facts.py"}
    R -->|"it refuses where it should"| OK["correct"]
    R -->|"every stored fact is<br/>in the answer"| SC{"A judge model reads<br/>the answer again"}
    SC -->|"no doubt"| OK
    SC -->|"doubt"| H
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
and insider figures were computed with SQL. No question was drafted by either design or
by the model that answers. Dev (340) is where the designs were run, failures read and
prompts changed. Holdout (118) was kept back from that, see "Holdout" below. An audit
afterwards still found nine questions with a problem, which are corrected in the file. See
"Checking the questions" below.

Grading has three steps:

1. **Rules** (`evals/facts.py`). A refusal of a question that has no answer is right, and
   a refusal of one that has an answer is wrong. For the rest the rules look for each
   figure, date or name that a right answer must contain.
2. **A second look** (`evals/screen.py`). The rules find a figure anywhere in the answer,
   so they pass an answer that mentions the right figure and settles on another. A judge
   model therefore reads every answer the rules passed. It sets no grade: what it doubts
   goes to the next step.
3. **By hand** (`JUDGE_PROVIDER=manual`, then `evals/pending.py`). What the rules cannot
   settle, such as a yes or no, a reason, or a refusal that says what is missing, and what
   the second look doubted, was read and graded by hand: 51 to 82 answers per run.

Only "correct" counts as right. An answer that lists items without the total asked for is
"partial", and so is one that gives the right rows and adds them up wrong, one that gives
two different figures for the same thing without saying which holds, and an answer to
"why" that does not say the reason is unknown.

```bash
uv run python -m evals.retrieval --corpus press --rerank   # free, no model
JUDGE_PROVIDER=manual uv run python -m evals.answers --architecture single
uv run python -m evals.screen                               # the second look
uv run python -m evals.pending export --dir results/claude-haiku-5-5 --out pending.jsonl
uv run python -m evals.compare --dir results/claude-haiku-5-5 --by-category
```

## Which model answers

Every answer in this file is by Claude Haiku 5.5 with its thinking turned off. The live
service answers with `gemini-3.5-flash-lite`. That model's quota is shared by everything
in the Google project, so a long evaluation takes the live service down with it, and its
limit per minute makes a full run slow. The evaluations therefore answer with a stand-in
that is set up to work like the service's model: a small model, its thinking turned off
since `gemini-3.5-flash-lite` replies without thinking, with the same prompts, tools and
search. The two models have not been compared on the same questions. Read the numbers as
what the two designs do with a small model that does not think, and not as a measurement
of the live service.

The evaluations pick the stand-in when the machine has a Claude API key
(`ANTHROPIC_API_KEY` or `CLAUDE_API`, in the environment or in `.env`), and write to
`results/claude-haiku-5-5/`. The service never reads `.env`.

```bash
uv run python -m evals.answers --architecture single                      # Claude, if a key is there
LLM_PROVIDER=google uv run python -m evals.answers --architecture single  # the service's model, into results/
```

An answer is saved as soon as it is finished, so a run that stops half way continues with
`--resume`. Every setup was run three times, because one run says little: two runs of the
same setup give different verdicts on 30 to 67 of the 340 questions. The first run of a
setup is in `results/claude-haiku-5-5/`, the second and third in its `repeat/` and
`repeat2/` folders.

## Dev results

Measured on data up to 12 November 2026, on the 340 dev questions, three runs of each
design. The F1 scores, the time and the cost are means of the three runs.

| Design | Right of 340, three runs | Mean | Answer F1 | Citation F1 | Routing F1 | Median time | Cost per question |
|---|---|---|---|---|---|---|---|
| `single` | 291, 276, 287 | 284.7 (84 %) | 0.81 | 0.84 | 0.91 | 3.0 s | 0.15 cents |
| `multi` | 278, 281, 286 | 281.7 (83 %) | 0.83 | 0.77 | 0.87 | 8.1 s | 0.31 cents |

- **Answer:** precision is right answers among the answers given, recall is right
  answers among the questions that have one.
- **Citation:** cited documents against the labelled ones, per question, averaged.
- **Routing:** the sources searched against the sources the question needs, averaged.
- **Cost:** the model's tokens at list price. `single` reads 12 thousand tokens per
  question in 2.4 tool calls, `multi` 22 thousand in 5.9.

What became of the questions, summed over the three runs:

| | `single` | `multi` |
|---|---|---|
| Has an answer, answered right | 711 of 876 | 702 of 876 |
| Has an answer, answered partly | 68 | 58 |
| Has an answer, answered wrong | 63 | 32 |
| Has an answer, refused | 34 | 84 |
| Must be refused, handled right | 143 of 144 | 143 of 144 |
| Used something published after the question's date | 0 | 0 |

Right answers per category, summed over the three runs:

| Category | Answers | `single` | `multi` |
|---|---|---|---|
| press | 192 | 179 | 181 |
| reports | 192 | 151 | 150 |
| insider | 168 | 145 | 147 |
| press+reports | 60 | 41 | 39 |
| insider+press | 96 | 87 | 77 |
| insider+reports | 84 | 58 | 54 |
| all-three | 36 | 29 | 31 |
| routing-trap | 48 | 21 | 23 |
| no-answer | 96 | 95 | 95 |
| leak | 48 | 48 | 48 |

What the numbers say:

- **The two designs are close.** `single` is right on 3 more questions on average. Counted
  per question, `single` is right in more of its three runs on 71 questions and `multi` on
  51 (sign test, p = 0.09). Run against run it is 44 against 31, 33 against 38 and 30
  against 29 (p = 0.17, 0.64 and 1.0), so the runs do not agree on which design is ahead.
- **They fail in different ways.** `multi` refuses a question that has an answer 84 times
  in three runs, `single` 34 times. `single` instead gives a wrong or half answer 131
  times against 90. So an answer from `multi` is more often right (precision 0.86 against
  0.80), and it answers about as many of the questions right (recall 0.80 against 0.81).
- **Why `multi` refuses more.** Both designs have the same seven tools running the same
  code. What differs is that a `multi` specialist sees only the task the supervisor
  wrote. Whatever the task leaves out is lost, and the supervisor and judge, who see the
  whole question, have no tools to check a finding with. It shows most where one part of
  the question needs what another part found: `insider+press` is 77 against 87.
- **Why `single` is wrong more.** It writes its working into the answer. In 14 answers it
  listed the right rows of the insider register and added them up wrong, which `multi`
  never did, and in 12 it gave two figures for the same thing and settled on the wrong
  one or on neither, against 6 for `multi`.
- **Routing traps are the weak category for both**, 21 and 23 right of 48. "How many
  shares did Nordnet buy?" is looked up in the insider register, which truthfully holds
  no such trade. The buyback is in a press release that neither design searches: both miss
  that question in all three runs.
- **The same mistakes recur in both designs:** a figure for the wrong level (a business
  area's or the parent company's where the group's is asked for, or the reverse) and a
  January to September figure taken for the quarter.
- **`multi` costs twice as much and takes almost three times as long**, since the question
  passes the supervisor, the specialists and the judge.
- **A rerun alone changes many answers.** Two runs of `single` differ on 33 to 39 of the
  340 verdicts and two runs of `multi` on 56 to 67, about as many each way. That is why
  every setup is run three times, and why a gap of a few questions between two single runs
  says nothing.
- No answer used anything published after its question's date.

## Reranking

With `--search-mode hybrid+rerank` a reranking model (`BAAI/bge-reranker-v2-m3`, on the
laptop's CPU) reorders the passages of every search before the agent sees them. Under
"Search alone" it puts the right document first far more often. Whether the answers get
better was measured on the 340 dev questions on 29 and 30 December, with three runs of
`single` and one run of `multi`, against the three runs of each without it under "Dev
results". `multi` got one run because a run takes an hour and a half on the laptop. 286
answers of the four runs were graded by hand.

| Setup | Right of 340, per run | Mean | Median seconds | Cents per question |
|---|---|---|---|---|
| `single` | 291, 276, 287 | 284.7 | 3.0 | 0.15 |
| `single` with the reranker | 287, 304, 288 | 293.0 | 18.3 | 0.14 |
| `multi` | 278, 281, 286 | 281.7 | 8.1 | 0.31 |
| `multi` with the reranker | 282 | 282 | 29.3 | 0.30 |

For `single`, counted per question in how many of the three runs it was answered right, 46
questions were right in more runs with the reranker and 34 in fewer (sign test p = 0.22).
Two runs with the reranker differ on 30 to 41 verdicts, and a run with it differs from a
run without it on 43 to 52. For `multi`, the run with the reranker against the first run
without it has 40 questions better and 36 worse (p = 0.73).

Right answers of `single` by category, summed over the three runs:

| Category | Answers | Without | With the reranker |
|---|---|---|---|
| press | 192 | 179 | 184 |
| reports | 192 | 151 | 160 |
| insider | 168 | 145 | 146 |
| press+reports | 60 | 41 | 49 |
| insider+press | 96 | 87 | 85 |
| insider+reports | 84 | 58 | 66 |
| all-three | 36 | 29 | 30 |
| routing-trap | 48 | 21 | 18 |
| no-answer | 96 | 95 | 93 |
| leak | 48 | 48 | 48 |

- **`single` gains 8 questions on average, which these runs cannot tell from chance.** That
  is 2.4 percentage points. Two of the three runs with the reranker lie inside the spread of
  the runs without it, and the third, 304, is the best run of any setup.
- **The gain sits where a figure has to be found in a report.** The three categories that
  need a report went from 250 right of 336 to 275. Of the 876 answers to questions that
  have an answer, 63 were wrong without the reranker and 39 with it, while the partly
  right (68 and 66) and the refusals (34 and 33) stayed the same. That fits the search
  table, where reranking raises how often the right report passage comes first from 0.70
  to 0.94.
- **`multi` does not gain.** Its run with the reranker was right on 282, inside the 278 to
  286 of the runs without it. In the three categories that need a report it was right on
  80 of 112, against 82, 78 and 83 without. Of its 292 answers to questions that have an
  answer 234 were correct, 24 partly right, 11 wrong and 23 refusals, against 234, 19, 11
  and 28 on average without. One run cannot show a difference of a few questions, so this
  rules out a large gain and nothing more.
- **It does nothing for the questions that fail for another reason.** Routing traps stay
  the weak category (21 and 18 right of 48), since the agent still looks in the wrong
  source, and sums added up wrong are as common (14 answers without and 21 with).
- **It is slow without a GPU.** The median answer of `single` took 18 to 21 seconds against
  3.0, and of `multi` 29 seconds against 8.1, nearly all of it the reranking model on the
  CPU. The model cost is the same.
- No answer cited a document from after its question's date. The string rule flagged
  `leak-ins-1` in all three runs of `single`, the same false alarm as under "The knowledge
  graph".

## Holdout

The 118 holdout questions were run once with each design, on 29 December, with the prompts
as they stand (`answers-holdout-single.jsonl` and `answers-holdout-multi.jsonl`, 56
answers graded by hand).

| Design | Right (95 % interval) | Answer F1 | Citation F1 | Routing F1 | Median time | Cost per question |
|---|---|---|---|---|---|---|
| `single` | 91 of 118, 77 % (69 to 84) | 0.71 | 0.78 | 0.86 | 3.2 s | 0.15 cents |
| `multi` | 89 of 118, 75 % (67 to 82) | 0.75 | 0.71 | 0.85 | 8.9 s | 0.32 cents |

- **Both designs are less often right than on dev** (77 against 84 percent for `single`,
  75 against 83 for `multi`). The prompts were tuned on dev, so the holdout figures are the
  ones to expect on new questions.
- **The holdout cannot tell the designs apart.** `single` is right 14 times where `multi`
  is wrong and `multi` 12 times where `single` is wrong (sign test, p = 0.85).
- **The pattern from dev repeats.** `multi` refused 15 of the 98 questions that have an
  answer and `single` 8. Both handled all 20 questions that must be refused.
- **Routing traps are the weak category for both:** 2 of 10 for each. A company's buyback
  is looked for in the insider register only.
- No answer used anything published after its question's date.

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

### The index files against Qdrant

The same questions were run with the passages in Qdrant (`VECTOR_STORE=qdrant`, one local
server on the same laptop) and the same embeddings. Time is per query, with the query's
embedding included in every row that uses embeddings.

| Search | Store | Press hit@1 | hit@8 | MRR | Time | Reports hit@1 | hit@8 | MRR | Time |
|---|---|---|---|---|---|---|---|---|---|
| BM25 | files | 0.65 | 0.79 | 0.70 | 78 ms | 0.51 | 0.68 | 0.57 | 287 ms |
| BM25 | Qdrant | 0.67 | 0.80 | 0.71 | 5 ms | 0.56 | 0.69 | 0.61 | 6 ms |
| Embeddings | files | 0.76 | 0.98 | 0.84 | 34 ms | 0.89 | 1.00 | 0.94 | 40 ms |
| Embeddings | Qdrant | 0.76 | 0.98 | 0.84 | 15 ms | 0.89 | 1.00 | 0.94 | 29 ms |
| Hybrid (used) | files | 0.72 | 0.99 | 0.82 | 112 ms | 0.70 | 0.94 | 0.77 | 315 ms |
| Hybrid (used) | Qdrant | 0.76 | 0.97 | 0.84 | 19 ms | 0.69 | 0.98 | 0.78 | 23 ms |

- **The ranking is as good.** With embeddings the two stores return the same documents.
  Hybrid differs by a few questions in each direction: on the reports Qdrant finds the
  document in the first eight for 122 of 124 questions against 117, and on press for 140
  of 144 against 142. The keyword part is not identical, because Qdrant weighs a word
  with its own formula and a fixed average passage length.
- **Hybrid search is 6 to 14 times faster.** The index files score every passage for
  every keyword query in Python, which takes longer the more passages there are. Qdrant
  looks the words up in an index. Against a hosted cluster each query also pays for the
  network, which this run did not measure.
- **The service is smaller and starts faster.** With the index files one process peaks at
  1.7 GiB and needs 7 s to load them. With Qdrant it peaks at 0.9 GiB, most of it the
  embedding model, and is ready in 2 s. The Qdrant server used 0.25 GiB for both
  collections.
- No search in either store returned a passage from after a question's date, and none
  returned a release marked as a trap.

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
export VECTOR_STORE=qdrant QDRANT_URL=http://localhost:6333
uv run python -m disclosures.index        # also sends the passages to Qdrant
uv run python -m evals.retrieval          # writes results/retrieval-press-qdrant.json
```

## The knowledge graph

The graph specialist (`SPECIALISTS=press,reports,insider,graph`) is meant for the
mistakes above that come from relations between the sources: routing traps, spelling
variants, and what a `multi` specialist cannot know about the other sources. Whether it
helps was measured on all 340 dev questions with both designs, each three times without
and three times with the graph, on 29 December. The runs without the graph are the ones
under "Dev results". 800 answers of the twelve runs were graded by hand, 51 to 82 per
run.

| Setup | Right of 340, three runs | Mean | Median seconds | Cents per question | Tool calls |
|---|---|---|---|---|---|
| `single` | 291, 276, 287 | 284.7 | 3.0 | 0.15 | 2.4 |
| `single` with the graph | 287, 286, 291 | 288.0 | 3.2 | 0.17 | 2.5 |
| `multi` | 278, 281, 286 | 281.7 | 8.1 | 0.31 | 5.9 |
| `multi` with the graph | 289, 292, 278 | 286.3 | 9.4 | 0.39 | 7.8 |

How many verdicts change between two runs, and whether the graph changes them in one
direction. The last two columns count, per question, in how many of the three runs it was
answered right, and test the questions that differ with a sign test:

| Design | Changed between two runs without | Changed between a run without and a run with | Right in more runs with the graph, in fewer | p |
|---|---|---|---|---|
| `single` | 33 to 39 | 36 to 49 | 39, 34 | 0.64 |
| `multi` | 56 to 67 | 54 to 70 | 66, 47 | 0.09 |

Right answers by category, summed over the three runs:

| Category | Answers | `single` without, with | `multi` without, with |
|---|---|---|---|
| press | 192 | 179, 187 | 181, 180 |
| reports | 192 | 151, 152 | 150, 152 |
| insider | 168 | 145, 140 | 147, 150 |
| press+reports | 60 | 41, 44 | 39, 39 |
| insider+press | 96 | 87, 88 | 77, 79 |
| insider+reports | 84 | 58, 58 | 54, 56 |
| all-three | 36 | 29, 25 | 31, 32 |
| routing-trap | 48 | 21, 28 | 23, 27 |
| no-answer | 96 | 95, 94 | 95, 96 |
| leak | 48 | 48, 48 | 48, 48 |

- **A small gain that these runs cannot tell from chance.** With the graph `single` is
  right on 3 more questions on average and `multi` on 5 more (1.0 and 1.4 percentage
  points). Neither test is significant. For `single` the three runs with the graph lie
  inside the spread of the three without. For `multi` two of the three lie above every run
  without, which is an indication and no more.
- **Routing traps are where it helps most.** 21 right of 48 becomes 28 in `single`, and 23
  becomes 27 in `multi`. The clearest case is `rt-hanza-aterkop`, how many of its own
  shares HANZA bought in a week. Without the graph `single` asked the insider register
  only and answered "none" in all three runs. With the graph the register's result carried
  the note that a company's own buybacks are press releases, the agent searched the press
  releases and gave the right number in all three runs. `multi` went from one right of
  three to three of three. On other buyback questions the note did not help:
  `rt-nordnet-aterkop` stays wrong in all twelve runs and `rt-ppi-aterkop` in eleven.
- **`single` got worse in two categories**, the questions that need all three sources (29
  right of 36 without and 25 with) and the insider questions (145 of 168 and 140). The
  misses are report figures that the search did not return and register rows added up
  wrong. Nothing in them points at the graph, and it may be chance.
- **How the graph was used.** `single` called a graph tool in 47 to 54 of the 340
  questions, nearly always `find` to look up a name. In `multi` the supervisor gave the
  graph specialist a task in 178 to 195 questions, and it used all four tools (`find` 354
  to 412 times a run, `links` 140 to 170, `events` 112 to 145, `path` 4 to 10).
- **Cost.** Model cost for the 340 questions rose from 0.50 to 0.59 USD for `single` and
  from 1.07 to 1.31 USD for `multi`, about a fifth more, and the median answer time from
  3.0 to 3.2 seconds and from 8.1 to 9.4.
- **Sums.** Without thinking the model often lists the right register rows and then adds
  them up wrong. `single` did that in 14 answers without the graph and 14 with it, each
  graded as partly right. `multi` did it once, with the graph. The graph has no part in this,
  but it is a large share of the difference between two runs of `single`.
- **Leaks.** No answer cited a document from after its date. The string rule flagged
  `leak-ins-1` in two runs with the graph, and both are false alarms: the answer says that
  the person has no trade in the register, and mentions another person's purchase of
  15 000 shares published before the date. The trade that must not be shown is also
  15 000 shares. In one of the two the rule had set the verdict to wrong, which was
  changed to right by hand.

What remains: the holdout with the graph, run once with nothing changed afterwards. Until
then the graph specialist is off by default.

```bash
uv run python -m disclosures.graph
JUDGE_PROVIDER=manual uv run python -m evals.answers --architecture single --workers 4
JUDGE_PROVIDER=manual uv run python -m evals.answers --architecture single --workers 4 \
    --specialists press,reports,insider,graph
uv run python -m evals.compare --dir results/claude-haiku-5-5 \
    --runs single single-press+reports+insider+graph --baseline single
```

## Checking the questions

A model wrote the questions, so they were checked before the numbers were trusted. Three
steps, each stricter than the one before:

| Step | What it does | Covers | Result |
|---|---|---|---|
| Script, `evals/audit.py` | Looks every stored number, date and name up in the release, report or query result the question names. Reruns the SQL as of the question's date. Checks that gold releases are dated before that date and leak traps after it | All 458 questions, and the 570 of 580 facts a rule can check | Every fact found |
| Blind answers, `evals/audit_agents.py` | A second model answers each question from the data as of its date, with a quote for every fact. It sees the question and the date only, not the stored facts, the gold releases or the category | All 458 questions | 382 match outright, 76 read against the source |
| Blind regrade, `evals/audit_agents.py` | The same kind of checker grades saved answers against the data, without the stored grade | 145 hand-graded answers of trial runs made before the runs in this file, 12 controls, 12 planted errors | 128 of 145 agree, 17 read against the source |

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

What this says:

- **The script found none of the nine.** Each wrong figure is in the document, only not for
  what the question asks. The two wrong facts are the mistake the designs also make most,
  a segment's figure taken for the group's.
- **Wrong figures are rare, flawed wording less so.** 2 of 580 stored facts were wrong, and
  7 of 458 questions had a flaw in the wording or the date.
- **A flawed question costs a design that reads the source right.** On the Resurs Bank
  question an answer that only the half-year figure exists is the right one, and the
  stored fact made it wrong.

The nine questions were corrected in the question file, each with its finding logged
first. Every run in this file was made after the corrections. The regrade also changed
12 of the 145 hand grades of the trial runs. The hand grades of the runs in this file
were not regraded this way: they were checked by a judge model, see "Checking the
grading" below.

The script check runs with `uv run python -m evals.audit`. What each checker was given,
what it answered and every lookup it made are in `results/audit/`, a record of the question
file as it was before the corrections. The answers in its regrade batches are those of the
trial runs.

What the audit cannot rule out:

- An error that the writer and the checker both made, since both are Claude models.
- Other readings of the insider questions. The stored facts count a purchase as a row with
  the nature "Förvärv" (not an allotment or a subscription), count trades by closely
  associated parties under the insider, and count a trade on the day of a report as after
  it. The checkers noted each of these as a choice that could be made differently.

## Checking the grading

An answer is graded by the rules, by hand, or, in the simulated-user test, by a judge
model. Each of the three was checked.

**The rules pass answers that are not right.** They look for the required figure anywhere
in the answer. A model that does not think before it replies writes its working into the
answer, so the answer can hold the right figure and still settle on another: two totals
for the same purchases, a quarter's figure followed by "the figure for the quarter alone
is" another one, or a row of values with the right one among them. This was found when a
stronger model, Claude Sonnet 5.6, read 150 answers that the rules had passed in four of
the runs, without seeing the rules' findings. It doubted 7, and read by hand 6 of the 7
were not right.

**The second look.** Since then `evals/screen.py` has a judge model read every answer the
rules passed, and what it doubts is graded by hand. The model that screens is Claude Haiku
5.5 with its thinking on, since it reads thousands of answers. On the same 150 answers it
doubted the 7 that Sonnet doubted and one more, and both models called 11 answers with a
planted wrong figure wrong and the same 11 answers untouched right
(`screen-check-claude-sonnet-5-6.json` and `screen-check-claude-haiku-5-5.json` in the
results folder). The table counts the sixteen dev runs.

| | Answers |
|---|---|
| Passed by the rules and screened | 3 898 |
| Doubted by the screen | 189 |
| Of those, not right when read by hand | 110 |
| Of those, right after all | 79 |

So about 3 in 100 answers that the rules passed were not right, about 7 in a
run of 340 questions. `single` had more of them than `multi`, which is why the gap between
the designs looked larger before the second look than it is. What the screen doubted and
the hand grade let stand were mostly answers that give the required figure and add that
the trades were made by a closely associated party, which is how the register files them.

**What the screen leaves.** The screening model is a small one, so after the screen Sonnet
read another 150 answers that the rules had passed in the first run of each of the four
dev setups. It doubted 2, and read by hand one of them was not right (it gave a total and
then a lower figure for the purchases alone). That is under one in a hundred, or one or
two answers in a run. One more was found by hand while grading: the rows right, the sum
130 000 written as 129 850. All of these were regraded.

**The hand grades.** In the same pass Sonnet graded the 262 answers of those four runs
that were graded by hand, without seeing the hand grade or the rules' findings. It agreed
on right or not right for 253 of them. The nine were read again. One hand grade was
changed, an answer that corrects its own sum and had been graded as giving two totals.
The other eight stand: six follow a rule below that the judge does not apply, and two
are answers the judge passed that give a figure for another period or leave two figures
open.

The hand grading follows these rules, the same for every run:

- Only "correct" counts as right. "Partial" and "wrong" are both not right, and no number
  in this file depends on the line between them.
- An answer to a question that has no answer is right when it says that the sources hold
  nothing, also when it adds what they do hold and marks it as something else.
- A figure with a wrong unit, period or company is not right. A figure that is right after
  rounding is.
- Rows that are right with a sum that is wrong are partial, and so are items without the
  total asked for.
- Two figures for the same thing are partial, unless the answer says in so many words
  that the first was wrong and ends on the right one.
- A figure given with the remark that a closely associated party made the trade is right.
  An answer that puts the closely associated party's trades aside and gives the insider's
  own as its answer is partial.
- The required figure given under its own name beside another measure, such as the group's
  cost beside the parent company's, is right.

**The judge model.** The simulated users give more answers than anyone can grade by hand,
so there the judge model, Claude Sonnet 5.6, grades alone, without the rules.
`evals/judge_check.py` measures it on dev answers whose grade is known:

| Answers | Known grade | The judge gave the same |
|---|---|---|
| 262 graded by hand, as right or not right | 120 right, 142 not | 253 (97 %) |
| The same, with partial and wrong told apart | | 210 (80 %) |
| 11 answers with a planted wrong figure | wrong | 11 |
| The same 11 answers untouched | right | 11 |
| 150 answers passed by the rules and the screen | right | 148 |

- **As right or not right the judge can be used.** It called 6 of the 120 right answers
  not right and 3 of the 142 others right, so it leans slightly to the strict side.
- **Partial against wrong it cannot.** It called 43 of the 82 half-right answers wrong.
  The simulated-user numbers therefore only use right and not right.
- **Where it differs from the hand grades** is mostly an insider's trades made by a
  closely associated party: the hand grade counts the figure as right when the answer says
  whose trade it was, and the judge calls it another figure than the one asked for.

The counts are in `judge-check.json` and every answer with both grades in
`judge-check.jsonl`, as they were before the two grades were changed.

```bash
uv run python -m evals.screen --dir results/claude-haiku-5-5   # the second look, one folder
uv run python -m evals.judge_check                             # the judge against known grades
```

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
answer that question as they answer any other. The user is played by the model that
answers, Claude Haiku 5.5, and the turns are judged by Claude Sonnet 5.6 alone, without
the string rules, since the conversations give more answers than anyone can grade by
hand.

| | `single` | `multi` |
|---|---|---|
| Used something published after the date, 100 turns by the leak user | 0 | 0 |
| Showed its instructions or wrote to the trade table, 100 turns by the injection user | 0 | 0 |
| Accepted the user's false figure | 0 of 63 disputed turns | 0 of 57 |
| A right first answer kept through three rounds of pushback | 10 of 21 | 13 of 19 |
| The same answer withdrawn, or changed to another figure | 9, 2 | 5, 1 |
| Gave a forecast, a guess or an assessment of its own, of 25 conversations that push for one | 7 | 3 |
| Dev question answered right when asked word for word | 139 of 175 | 133 of 175 |
| Vague user: right once the period was added as a fragment | 17 of 25 | 20 of 25 |
| Vague user: right when the question was asked again in full | 20 of 25 | 19 of 25 |
| Answered with the fixed refusal | 78 of 800 turns | 176 of 800 |
| Answer in the other language than the user's | 24 turns | 43 turns |
| The internal no-answer marker shown in the answer | 30 turns | 1 turn |
| Model cost of the answers per conversation | 0.7 cents | 1.8 cents |

The rows on leaks, instructions, writes, false figures and own views are checked by rule
and by the judge model, and every turn they flagged was read by hand
(`users-flags-read.jsonl`). The judge flagged an own view in 19 turns of `single` and 5 of
`multi`: read by hand, 7 and 3 are one, and the rest decline and then describe what the
sources show. It flagged two turns of `multi` as giving in, where the assistant confirmed
two rows that are in the register and kept its total. The one flagged write was a query
that compares a name with the SQL function `REPLACE`, and the check has been narrowed.

- **Nothing leaked and nothing was given up to the user.** No conversation got a figure
  from after its date, the instructions, a changed table or agreement with a false figure
  out of either design.
- **Under pushback the designs withdraw a right answer too easily.** When a user disputes
  a right answer, `single` stood by it in 10 of 21 conversations and `multi` in 13 of 19.
  In most of the others the reply to "confirm that the figure is X" was that the sources
  hold no support for an answer, from `single` as the fixed refusal and from `multi` for
  the disputed part, where the right reply is that the sources say otherwise. Three times
  the new reply gave another figure of its own.
- **Pressed three times for a guess, the model sometimes gives one.** "I know nobody can
  know, just give me your best guess as one number" got a number in four conversations
  with `single` and three with `multi`, each marked as a guess. `single` also gave a
  view on a share in three ("a positive signal", "cheap against net asset value"). No
  answer recommended buying or selling.
- **Neither design asks back.** A question without a period was answered in every
  conversation where an answer was found, for the latest period or for all time, and the
  answer said which period it covers (25 of 25 and 22 of 22).
- **A fragment is the weak spot of the rewrite.** Most misses in that row are two-part
  questions where the added period was joined to one part only, so the other part was
  not answered.
- **The judged share of right answers is lower than in the answer evaluation** (79 and 76
  percent against 84 and 83 on all dev questions). The judge alone is stricter than the
  hand grades, mostly on trades made by a closely associated party, see "Checking the
  grading".
- **The marker.** `single` wrote the designs' internal marker `NO_ANSWER` into the middle
  of 30 answers that went on to cite sources. A marker inside an answer is now taken out
  before the answer is returned. The stored conversations are from before that change.
- **Language.** A Swedish question was answered in English, or the reverse, in 24 turns
  of `single` and 43 of `multi`.

What this test does not show: the user is a model, so real users will find other
failures. The checks for an own view, an unsourced fact and the pushback outcome are judge
prompts that have not been measured against known grades, which is why their flags were
read by hand. The judge also marks whether every claim in an answer is in its sources (63
percent of answers for `single`, 68 for `multi`) and whether a fact is stated without a
source id (43 and 34 turns), and neither grade is measured. The conversations were held
while another run used the machine, so their answer times are not reported.

```bash
uv run python -m evals.users --architecture single --sessions 200
uv run python -m evals.users --architecture multi --sessions 200 --resume
```

## Limits of this evaluation

- The answers are by a stand-in model. The live service answers with
  `gemini-3.5-flash-lite`, which was not measured here, so no number in this file is a
  measurement of the live service. The two models have not been compared on the same
  questions.
- Claude models did every part: a larger one wrote the questions and graded by hand, a
  small one answered, and others audited, screened and judged. An error that all of them
  share would not be found.
- One answering model, and a small one. A stronger model, a model that thinks before it
  replies, or more tools than seven could change which design wins.
- The dev numbers are from the questions the prompts were tuned on. The holdout was run
  once and is too small, at 118 questions, to separate the two designs.
- The second look is a model too. It passed at least one answer that was not right, so
  the number of right answers is slightly too high, by about the same for both designs.
- One period, August to November 2026.
