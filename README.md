# Swedish Disclosure RAG

An analyst assistant for companies listed on Nasdaq Stockholm, answering from press
releases, report PDFs and the insider-trade register with a source for every claim.
Questions can be in Swedish or English.

It comes in two designs that share every tool, search and rule. In `multi`, a supervisor
delegates tasks to three specialist agents and a judge combines their findings. In `single`,
one agent holds all the specialists' tools. On 340 evaluation questions in ten categories
the single agent is right more often (94 % against 89 %, p = 0.01), see Evaluation.

Live demo: https://disclosures-api-bgfm7xmzdq-lz.a.run.app (limited to 50 questions per day).
It holds data from 1 August 2026 onwards, updated twice every weekday.

| Specialist | Source | How it answers |
|---|---|---|
| `press` | Press releases from Nasdaq's company news service | Hybrid search over passages, or the newest releases first |
| `reports` | The report PDFs attached to those releases | Hybrid search over passages, or the newest reports first, cited by page |
| `insider` | Insider trades from Finansinspektionen's register | Writes SQL against a table |

> "Vilken soliditet redovisade MEKO efter tredje kvartalet 2026, och har vd köpt aktier i
> bolaget under hösten?"
>
> MEKO redovisade en soliditet på 36,2 procent per den 30 september 2026 [R7]. Ja, MEKO:s
> VD Pehr Oscarsson har köpt aktier under hösten 2026: 20 000 aktier den 2 september till
> kursen 71,80 SEK och 25 000 aktier den 2 oktober till kursen 65,72 SEK [I2].
>
> [R7] MEKO AB, delårsrapport januari - september 2026, page 7 · [I2] query of the insider-trade register

## How it works

Collecting data, twice per weekday:

```
Nasdaq news service ──> press releases ──┐
                    └─> report PDFs ─────┼──> SQLite ──┬──> two search indexes ──> bucket
Finansinspektionen ───> insider trades ──┘             └──> insider-trade table ─> BigQuery
```

The service loads the indexes only when it starts. So after each run the job asks the
service's `/health` endpoint which index versions it has loaded. If they are not the ones
just published, the job starts a new revision of the service and waits until it reports
them. The old revision answers in the meantime.

Answering a question with `multi`:

```
                       ┌──> press ────> search the press index ────┐
question ──> plan ─────┼──> reports ──> search the reports index ──┼──> review ──> follow-ups ──> judge ──> answer
                       └──> insider ──> SQL on the trade table ────┘   (supervisor)  (at most one round)
```

The supervisor writes each specialist it chooses a self-contained task: the company, any
person, the exact dates and whether to sum, count or list. A specialist sees only that task,
never the user's question. The chosen specialists run in parallel, each in a loop of at most
five rounds of tool calls. The supervisor then reads their findings once and may send one
round of follow-ups, for example the insider trades on or after a report date that the first
round found. The judge combines the findings, and is skipped when only one specialist
answered.

With `single`, one agent holds all seven tools (`press_search`, `reports_latest`,
`insider_query_trades` and so on) and works through the question in at most eight rounds.

The multi-agent graph is built with LangGraph and the model is Gemini. There is no database
server and no vector database: each index is two files that the service loads into memory.

Under each answer the web client draws how it was made: which specialists the supervisor
asked and with what question, each specialist's searches or SQL with what they returned,
and what the judge combined. Selecting a step shows its details, with its time and tokens.
`POST /ask` returns all of it, so the picture needs no extra model calls.

Three rules are enforced in code, not in the prompts:

- **Point in time.** Every question has an "as of" date. The server applies it inside every
  search and around every SQL query, so no agent can see anything published later.
- **Grounded or refuse.** Everything a tool shows a model is a numbered source such as
  `[P2]`. An answer that cites no such source is replaced by a refusal.
- **Bounded SQL.** The insider specialist's query must be a single `SELECT` on the view
  `trades`. It can read no other table, gets at most 50 rows and runs read-only.

## Code map

| Part | Where |
|---|---|
| Ingestion, one module per source | `disclosures/ingest/` |
| SQLite store | `disclosures/store.py` |
| Passages and embeddings (multilingual E5 on CPU) | `disclosures/index.py` |
| BM25 and dense search with date filters | `disclosures/retrieve.py` |
| Specialists, supervisor, judge and the LangGraph graph (`multi`) | `disclosures/agents/` |
| The single agent | `disclosures/agents/single.py` |
| Bucket, warehouse, model and service-restart adapters | `disclosures/cloud/` |
| API: `POST /ask`, `GET /search`, `GET /health`, web client | `disclosures/app.py` |
| Daily job | `disclosures/job.py` |
| Questions, rule checks, hand grading and the comparison of designs | `evals/` |
| Audit of the questions and grades, and its corrections log | `evals/audit.py`, `evals/audit_agents.py`, `evals/corrections.jsonl` |
| Terraform for Google Cloud | `infra/` |

Only `disclosures/cloud/` imports a cloud SDK. Moving to another cloud means adding an
implementation there and rewriting `infra/`.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run python -m disclosures.ingest --since 2026-08-01   # throttled, takes over an hour
uv run python -m disclosures.index                        # the reports take a while
uv run pytest -q                                          # no network or model needed

# Search needs no credentials:
uv run uvicorn disclosures.app:create_app --factory --port 8080
curl 'localhost:8080/search?q=ny+vd&as_of=2026-11-05'

# Answers need a model, either a Gemini API key or Vertex AI:
GEMINI_API_KEY=... uv run uvicorn disclosures.app:create_app --factory --port 8080
GOOGLE_CLOUD_PROJECT=... uv run uvicorn disclosures.app:create_app --factory --port 8080
```

`SPECIALISTS=press` runs one specialist alone. `WAREHOUSE=bigquery` queries BigQuery
instead of the local SQLite file. `ARCHITECTURE=single` swaps the multi-agent design for the single agent, and
`SEARCH_MODE` changes how passages are ranked, both described under Evaluation.
`LLM_PROVIDER=azure` with `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and the
deployment name in `LLM_MODEL` uses Azure OpenAI in place of Gemini. All settings are in
`disclosures/config.py`.

## Evaluation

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
Holdout (118) is kept back and has not been run. An audit afterwards still found nine
questions with a problem, which are corrected in the file. See "Checking the questions"
below.

Grading is done mostly by rules (`evals/facts.py`): a figure, date or name the answer must
contain. What rules cannot settle, such as a yes or no, a reason, or a refusal that says
what is missing, was graded by hand (`JUDGE_PROVIDER=manual`, then `evals/pending.py`): 23
to 51 answers per run. Only "correct" counts as right. An answer that lists items without
the total asked for is "partial", and so is an answer to "why" that does not say the
reason is unknown.

```bash
uv run python -m evals.retrieval --corpus press --rerank   # free, no model
JUDGE_PROVIDER=manual uv run python -m evals.answers --architecture single
uv run python -m evals.pending export --dir results --out pending.jsonl
uv run python -m evals.compare --by-category                # the tables below
```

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

Search alone, without a model, on the dev questions that name the document holding the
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

### Checking the questions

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

Limits of this evaluation:

- Claude wrote the questions and hand-graded the answers the rules could not settle, so
  the reference answers and part of the grading come from one model. Gemini only answered.
  The audit above was also done by Claude models.
- One answering model, the smallest Gemini. A stronger model, or more tools than seven,
  could change which design wins.
- The holdout has not been run. The dev numbers are from the questions the prompts were
  tuned on.
- One period, August to November 2026.

## Deploy to Google Cloud

Needs the `gcloud` CLI, Terraform and a project with billing enabled.

```bash
gcloud auth login
gcloud auth application-default login
gcloud services enable cloudresourcemanager.googleapis.com serviceusage.googleapis.com --project PROJECT

cd infra
cp terraform.tfvars.example terraform.tfvars    # set project_id
terraform init && terraform apply
cd ..

gcloud storage cp data/releases.db gs://PROJECT-disclosures-data/releases.db
gcloud storage cp -r data/index gs://PROJECT-disclosures-data/
scripts/deploy.sh PROJECT
gcloud run jobs execute disclosures-ingest --project PROJECT --region europe-north1   # fills BigQuery
```

Pushes to `main` deploy through GitHub Actions once `github_repo` is set in
`terraform.tfvars` and the three repository variables named in
`.github/workflows/deploy.yml` are filled in. The workflow first runs the retrieval
evaluation and then answers a fixed sample of 30 dev questions from the press, reports and
leak categories, graded by the judge model. It stops on a low hit rate, a low share of right
answers or a leak.

The service keeps one instance warm and runs at most one. It answers six questions per
minute per address and 50 per day (`DAILY_QUESTION_CAP`). The counts are kept in memory, so
they start over when the instance restarts, which happens after each ingestion run that
brings new data. Each question costs
about 0.2 cents in tokens, and everything else stays inside the free tier at demo traffic.
Every question is logged as one JSON line that feeds a dashboard of volume, latency and cost.

## Status and limits

Deployed on Cloud Run and answering from the bucket indexes and BigQuery. The live service
still runs an earlier multi-agent version, without the review round, until the next deploy.
`ARCHITECTURE` (default `multi`) chooses the design it will run. Deploys through GitHub
Actions have not run yet, so the answer gate in the workflow is untested.

- In `multi` a specialist sees only its task. Whatever the supervisor leaves out of a task
  is lost, which is the main reason it trails the single agent.
- The web client draws one box per specialist. When the review sends a follow-up to a
  specialist that already ran, the box shows the later finding only.
- Hybrid search ranks worse than embeddings alone, because the keyword ranking has no
  Swedish stemming or stop words. It still gives answers that are as good or better.
- The Azure OpenAI adapter is only tested for construction, never against a live endpoint.
- `uv run python -m pytest -q` runs 92 tests.
- Report PDFs are read as plain text, so tables lose their layout.
- The `event` filter exists but nothing tags releases with events yet.
- Building the reports index from scratch takes about 100 minutes on a laptop. The daily
  job only embeds what is new.

## Data sources

Press releases and report PDFs come from Nasdaq's company news service
(`api.news.eu.nasdaq.com`), which is not a documented public API. Insider trades come from
the CSV export of Finansinspektionen's register (`marknadssok.fi.se`). Both are fetched
throttled. This repository holds code only, and every citation links back to the original.
Check both sites' terms of use before publishing a hosted copy.
