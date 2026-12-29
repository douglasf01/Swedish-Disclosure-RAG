# Swedish Disclosure RAG

An assistant that answers questions about companies listed on Nasdaq Stockholm. It reads
press releases, report PDFs and the insider-trade register, and gives a source for every
claim. Questions can be in Swedish or English.

Live demo: https://disclosures-api-bgfm7xmzdq-lz.a.run.app (limited to 50 questions per day).
It holds data from 1 August 2026 onwards and is updated twice every weekday.

> "Vilken soliditet redovisade MEKO efter tredje kvartalet 2026, och har vd köpt aktier i
> bolaget under hösten?"
>
> MEKO redovisade en soliditet på 36,2 procent per den 30 september 2026 [R7]. Ja, MEKO:s
> VD Pehr Oscarsson har köpt aktier under hösten 2026: 20 000 aktier den 2 september till
> kursen 71,80 SEK och 25 000 aktier den 2 oktober till kursen 65,72 SEK [I2].
>
> [R7] MEKO AB, delårsrapport januari - september 2026, page 7 · [I2] query of the insider-trade register

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Run it locally](#run-it-locally)
- [Code map](#code-map)
- [Deploy to Google Cloud](#deploy-to-google-cloud)
- [Status and limits](#status-and-limits)
- [Data sources](#data-sources)

## How it works

There are three sources, and each has a specialist that knows how to read it:

| Specialist | Source | How it answers |
|---|---|---|
| `press` | Press releases from Nasdaq's company news service | Searches passages, or lists the newest releases |
| `reports` | The report PDFs attached to those releases | Searches passages, or lists the newest reports, cited by page |
| `insider` | Insider trades from Finansinspektionen's register | Writes SQL against a table |

The data is collected twice per weekday:

```
Nasdaq news service --> press releases --+
                    +-> report PDFs -----+--> SQLite --+--> two search indexes --> bucket
Finansinspektionen ---> insider trades --+             +--> insider-trade table -> BigQuery
```

The assistant comes in two designs. They share every tool, the search and the rules, so
they can be compared fairly. The web page runs both on every question. `ARCHITECTURE`
selects the one that `POST /ask` and the evaluations use, and the default is `single`.

| Design | What it is |
|---|---|
| `single` | One agent that holds all seven tools and works for at most eight rounds |
| `multi` | A supervisor gives tasks to the three specialists, reviews what they found, and a judge writes the answer |

```
single:   question --> one agent with all seven tools --> answer

                            +--> press ----+
multi:    question --> plan +--> reports --+--> review --> judge --> answer
                            +--> insider --+
```

In `multi` the specialists run in parallel and see only the task the supervisor wrote, not
the user's question. The supervisor may send one round of follow-up tasks after the review.
The graph is built with LangGraph and the model is Gemini. There is no database server and
no vector database. Each search index is two files that the service loads into memory.

Three rules are enforced in code, not in the prompts:

- **Point in time.** Every question has an "as of" date. The server applies it inside every
  search and SQL query, so no agent can see anything published later.
- **Grounded or refuse.** Everything a tool shows the model is a numbered source such as
  `[P2]`. An answer that cites no source is replaced by a refusal.
- **Bounded SQL.** The insider query must be a single `SELECT` on the view `trades`. It
  gets at most 50 rows and runs read-only.

The web page sends each question to both designs at the same time and shows them side by
side: the two answers, what each took in time, model calls and tokens, and a diagram of how
each answer was made, with the searches or SQL and what came back. `POST /compare` returns
all of it, one line of JSON per design as each finishes. `POST /ask` answers with one design
and returns the same detail.

## Results

The two designs were measured on 458 questions in ten categories, written and checked
before any run. The 340 dev questions were used to tune the prompts. The 118 holdout
questions were kept back and run once at the end. Answers were graded by rules, and by
hand where the rules could not decide.

| | `single` | `multi` |
|---|---|---|
| Right on dev | 317 of 340 (93 %) | 303 of 340 (89 %) |
| Right on holdout | 104 of 118 (88 %) | 101 of 118 (86 %) |
| Answered a holdout question it should have refused | 0 of 20 | 4 of 20 |
| Used something published after the question's date | 0 | 0 |
| Median time per question | 2.8 s | 5.2 s |
| Model cost per question | 0.40 cents | 0.41 cents |

What the numbers say:

- **The single agent is at least as good and twice as fast.** It is right more often on
  dev (sign test, p = 0.05). On the holdout it is ahead by three questions, which is too
  few to rule out chance (p = 0.58).
- **The single agent refuses better.** It refused every holdout question that has no
  answer in the sources. `multi` answered four of them.
- **Expect the holdout figures on new questions.** Both designs score lower there than on
  dev, because the prompts were tuned on dev.
- **Why `multi` trails.** A specialist sees only its task. Whatever the supervisor leaves
  out of the task is lost, and the supervisor and judge have no tools to check a finding.
- **Both designs share some mistakes.** They take a division's figure for the group's, or
  a nine-month figure for the quarter. A company's share buyback is often looked for in
  the insider register, where it is not.
- **Two runs of the same design differ.** `single` changed verdict on 19 of the 340 dev
  questions between two runs and `multi` on 43. A gap of a few questions means little.

Other checks that were made:

| Check | Result |
|---|---|
| The questions and hand grades were audited by a second model that did not see the stored answers | 9 of 458 questions were corrected |
| The judge model was measured on answers with a known grade | It gave the same grade in 91 % of the hard cases |
| A model played eight kinds of user in 200 conversations per design | No leak, no revealed instructions and no accepted false figure in either design |
| The conversations showed four faults, which were fixed, and dev was run again | Wrong-language answers went from 21 and 44 to 0, with no loss in right answers |

The full write-up, with every table and how to rerun it, is in
[evals/README.md](evals/README.md).

## Run it locally

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run python -m disclosures.ingest --since 2026-08-01   # throttled, takes over an hour
uv run python -m disclosures.index                        # the reports take a while
uv run python -m pytest -q                                # 118 tests, no network or model needed

# Search needs no credentials:
uv run uvicorn disclosures.app:create_app --factory --port 8080
curl 'localhost:8080/search?q=ny+vd&as_of=2026-11-05'

# Answers need a model, either a Gemini API key or Vertex AI:
GEMINI_API_KEY=... uv run uvicorn disclosures.app:create_app --factory --port 8080
GOOGLE_CLOUD_PROJECT=... uv run uvicorn disclosures.app:create_app --factory --port 8080
```

Settings are environment variables, all listed in `disclosures/config.py`:

| Setting | What it does |
|---|---|
| `ARCHITECTURE=multi` | Uses the multi-agent design instead of the single agent in `/ask` and the evaluations |
| `SPECIALISTS=press` | Runs one specialist alone |
| `SEARCH_MODE` | Changes how passages are ranked |
| `WAREHOUSE=bigquery` | Queries BigQuery instead of the local SQLite file |
| `LLM_PROVIDER=azure` | Uses Azure OpenAI instead of Gemini, with `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and the deployment name in `LLM_MODEL` |

A follow-up question is sent together with the earlier turns:

```bash
curl localhost:8080/ask -H 'content-type: application/json' -d '{
  "question": "Och året innan?",
  "history": [{"question": "Vad var Karnovs EBIT andra kvartalet 2026?", "answer": "70 MSEK [R1]."}]
}'
```

One extra model call rewrites the follow-up into a question that stands on its own ("Vad
var Karnovs EBIT andra kvartalet 2025?"). That question is then answered like any other,
from the sources and inside their date limit. The reply holds it in the field `question`.

## Code map

| Part | Where |
|---|---|
| Ingestion, one module per source | `disclosures/ingest/` |
| SQLite store | `disclosures/store.py` |
| Passages and embeddings (multilingual E5 on CPU) | `disclosures/index.py` |
| Keyword and embedding search with date filters | `disclosures/retrieve.py` |
| The single agent | `disclosures/agents/single.py` |
| Specialists, supervisor, judge and the graph for `multi` | `disclosures/agents/` |
| Rewriting a follow-up question | `disclosures/agents/followup.py` |
| Bucket, warehouse, model and service-restart adapters | `disclosures/cloud/` |
| API and web client | `disclosures/app.py` |
| Daily job | `disclosures/job.py` |
| Questions, grading, comparison, audit and simulated users | `evals/` |
| Saved answers and grades of every run | `results/` |
| Terraform for Google Cloud | `infra/` |

Only `disclosures/cloud/` imports a cloud SDK. Moving to another cloud means adding an
implementation there and rewriting `infra/`.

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

- **Automatic deploys.** A push to `main` deploys through GitHub Actions, once
  `github_repo` is set in `terraform.tfvars` and the three repository variables named in
  `.github/workflows/deploy.yml` are filled in. The workflow first checks the search and a
  sample of 30 dev questions, and stops on a low score or a leak.
- **Fresh data.** The service loads its indexes when it starts. After each ingestion run
  the job checks which index versions the service has loaded, and starts a new revision if
  they are old.
- **Limits and cost.** The service runs one instance and answers six questions per minute
  per address and 50 per day (`DAILY_QUESTION_CAP`). A question on the web page runs both
  designs and counts once. Each design costs about 0.4 cents in tokens, so a question
  there costs about twice that. Every answer is logged as one JSON line that feeds a
  dashboard.

## Status and limits

Deployed on Cloud Run through GitHub Actions. The live page answers every question with
both designs.

- **One model.** All answers come from the smallest Gemini model. A stronger model could
  change which design wins.
- **One period.** The data and the questions cover August to November 2026.
- **Model-written questions.** Claude wrote the questions and did the hand grading, and
  Claude models audited both. An error that all of them share would not be found.
- **Names.** A middle name can hide a person: a search for "Karl Åberg" does not find
  "Karl Gunnar Åberg".
- **Buybacks.** A company's own share buyback is in a press release, but both designs
  often look for it in the insider register only.
- **Search.** Keyword search has no Swedish stemming or stop words, so hybrid search ranks
  worse than embeddings alone on the reports.
- **Report tables.** Report PDFs are read as plain text, so tables lose their layout.
- **Azure.** The Azure OpenAI adapter has never been run against a live endpoint.
- **Index build.** Building the reports index from scratch takes about 100 minutes on a
  laptop. The daily job only embeds what is new.

## Data sources

Press releases and report PDFs come from Nasdaq's company news service
(`api.news.eu.nasdaq.com`), which is not a documented public API. Insider trades come from
the CSV export of Finansinspektionen's register (`marknadssok.fi.se`). Both are fetched
slowly on purpose. This repository holds code only, and every citation links back to the
original. Check both sites' terms of use before publishing a hosted copy.
