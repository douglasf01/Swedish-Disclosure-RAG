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
- [Vector database and graph database](#vector-database-and-graph-database)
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

A fourth specialist, `graph`, is optional. It reads a knowledge graph that connects the
three sources: which company, person and press release belong together, and under which
spellings. See [Vector database and graph database](#vector-database-and-graph-database).

The data is collected twice per weekday:

```
Nasdaq news service --> press releases --+             +--> two search indexes --> bucket or Qdrant
                    +-> report PDFs -----+--> SQLite --+--> insider-trade table -> BigQuery
Finansinspektionen ---> insider trades --+             +--> knowledge graph -----> bucket or Neo4j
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
The agent graph is built with LangGraph and the model is Gemini. By default no database
server is needed: each search index is two files, and the knowledge graph one file, that
the service loads into memory. `VECTOR_STORE=qdrant` and `GRAPH_STORE=neo4j` move them
into a vector database and a graph database.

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
before any run. The 340 dev questions were used to tune the prompts and were answered
three times by each design. The 118 holdout questions were kept back and run once.
Answers were graded by rules, and by hand where the rules could not decide or a second
model doubted them.

The answers in every evaluation are by Claude Haiku 5.5 with its thinking turned off, a
stand-in for the service's `gemini-3.5-flash-lite` that does not use the service's quota
(see [which model answers](evals/README.md#which-model-answers)).

| | `single` | `multi` |
|---|---|---|
| Right on dev, three runs of 340 | 291, 276, 287 (84 %) | 278, 281, 286 (83 %) |
| Right on holdout | 91 of 118 (77 %) | 89 of 118 (75 %) |
| Refused a holdout question that has an answer | 8 of 98 | 15 of 98 |
| Answered a holdout question it should have refused | 0 of 20 | 0 of 20 |
| Used something published after the question's date | 0 | 0 |
| Median time per question | 3.0 s | 8.1 s |
| Model cost per question | 0.15 cents | 0.31 cents |

What the numbers say:

- **The two designs are about equally often right, and `single` is cheaper and faster.**
  `single` is ahead by three questions on dev and two on the holdout, which is within
  chance (sign test, p = 0.09 over the three dev runs and 0.85 on the holdout). It takes
  about a third of the time and half the cost.
- **They fail in different ways.** `multi` more often says it found nothing when the
  answer is in the sources. `single` more often gives a wrong or half answer.
- **Why `multi` refuses more.** A specialist sees only its task. Whatever the supervisor
  leaves out of the task is lost, and the supervisor and judge have no tools to check a
  finding.
- **Expect the holdout figures on new questions.** Both designs score lower there than on
  dev, because the prompts were tuned on dev.
- **Both designs share some mistakes.** They take a division's figure for the group's, or
  a nine-month figure for the quarter. A company's share buyback is often looked for in
  the insider register, where it is not.
- **Two runs of the same design differ.** `single` changed verdict on 33 to 39 of the 340
  dev questions between two runs and `multi` on 56 to 67. A gap of a few questions means
  little, which is why dev was run three times.

Other checks that were made:

| Check | Result |
|---|---|
| The questions were audited by a second model that did not see the stored answers | 9 of 458 questions were corrected |
| A second model read every answer the rules had passed | It doubted 189 of 3 898 answers in the dev runs. Read by hand, 110 of those were not right, about 7 in a run of 340 |
| The judge model was measured on 262 answers graded by hand | It agreed on right or not right for 97 % |
| A reranker was put in front of both designs | `single` was right on 287, 304 and 288 of 340 with it, against 291, 276 and 287 without (p = 0.22), at 18 seconds per answer on a CPU. `multi` was right on 282 in its one run, inside the 278 to 286 without it |
| A model played eight kinds of user in 200 conversations per design | No leak, no revealed instructions and no accepted false figure in either design. Under pushback a right answer was withdrawn in about a third of the conversations |

The full write-up, with every table and how to rerun it, is in
[evals/README.md](evals/README.md).

## Vector database and graph database

Both are optional. By default everything is in files that the service loads into memory,
which is what the live demo runs and what the results above were measured with.

### Why a knowledge graph

The store keeps each source in its own table. Nothing there says that the register's
"Nordnet AB (publ)" and the press releases' "Nordnet AB" are one company, that the person
a press release names as new CEO is the one who reports trades a week later, or that a
company's own share buyback is a press release and not an insider trade. The agents have
to work out those relations again on every question, and the evaluation shows that this
is where they go wrong:

- **The wrong source.** "How many shares did Nordnet buy?" is looked for in the insider
  register, where it is not. On these routing traps `single` is right in 21 of 48 dev
  answers and on 2 of 10 holdout questions, `multi` in 23 and on 2.
- **Name variants.** Insider purchases are missed when the register writes a company or a
  person in another way than the question does.
- **Lost context in `multi`.** A specialist sees only its task, so it cannot know what the
  other sources hold about the same company.

A knowledge graph states these relations once, so that an answer can be interpreted in
the light of them and does not depend on the model guessing them. It is built from the
store by rules, with no model, in about a second:

| Node | Count | | Edge | Count |
|---|---|---|---|---|
| company | 747 | | company `PUBLISHED` release | 3,046 |
| person | 1,380 | | release `ATTACHED` report | 683 |
| closely associated party | 298 | | person `ROLE` company | 1,464 |
| press release, tagged with the events it announces | 3,046 | | person `TRADED` company | 3,725 |
| report | 683 | | party `CLOSE_TO` person | 353 |
| | | | release `MENTIONS` person or company | 977 |

- **One company, every spelling.** Names are compared without legal form, and the
  register's LEI code joins the rest. 248 companies are found in both sources.
- **Events.** A press release is tagged from the exchange's category and its headline:
  report, buyback, management change, acquisition, share issue and nine more.
- **Point in time.** Every edge and every spelling carries the time it became public. A
  question as of a date follows only what was public then, like the other sources.
- **Fixed queries.** The `graph` specialist has four tools: `find` a company or person,
  list its `links`, list a company's `events`, and the `path` between two. The model
  writes no graph query, and every result is a numbered source such as `[G1]`.
- **Notes in the insider results.** With the graph on, a query of the insider register
  that names a company is also told what the register cannot show about it.

`GRAPH_STORE=neo4j` puts the same graph in Neo4j, where the tools run as Cypher queries.
Both stores give the same answers, which the tests check for every kind of query.

**What was measured.** Both designs answered all 340 dev questions three times without
and three times with the graph specialist. Three runs of each, because two runs of the
same setup already give different verdicts on 30 to 67 of the 340 questions.

| Design | Right without the graph, three runs | Right with the graph, three runs | Mean without, with | p | Routing traps right without, with |
|---|---|---|---|---|---|
| `single` | 291, 276, 287 of 340 | 287, 286, 291 | 284.7, 288.0 | 0.64 | 21, 28 of 48 |
| `multi` | 278, 281, 286 of 340 | 289, 292, 278 | 281.7, 286.3 | 0.09 | 23, 27 of 48 |

- **A small gain that cannot be told from chance.** With the graph `single` is right on 3
  more questions on average and `multi` on 5 more. Neither is significant. The runs of
  `single` with the graph lie inside the spread of the runs without. Two of the three
  `multi` runs with the graph lie above every run without.
- **The buyback note works where it is read.** The graph writes a note into the result of
  an insider query: that the company's own buybacks are press releases, and which other
  spellings its trades are filed under. On the question how many of its own shares HANZA
  bought in a week, `single` answered "none" from the insider register in all three runs
  without the graph. With it, the agent read the note, searched the press releases and
  gave the right number in all three. On two other buyback questions the note changed
  nothing.
- **How it was used.** `single` called a graph tool in about 50 of the 340 questions,
  nearly always `find` to look up a name. The supervisor in `multi` gave the graph
  specialist a task in about 190.
- **What it costs.** Model cost rose by about a fifth for both designs, and the median
  answer time from 3.0 to 3.2 seconds and from 8.1 to 9.4.

So the relations are needed to read these sources right, which is why the questions that
depend on them are the ones the designs miss. Stating them in a graph helped on some of
those questions, but not by enough to show in 340 questions with this model. The graph
specialist stays off by default. Not measured: the holdout with the graph. See
[evals/README.md](evals/README.md#the-knowledge-graph).

### Why a vector database

The index files are searched in the service's own memory: every keyword query scores
every passage in Python, and a new index means a restart. That is simple and it works at
82,000 passages, but time and memory grow with the data. Qdrant holds the same passages
with the same embeddings, and does the keyword search, the embedding search and their
fusion in one query with the date filter inside it. The two were measured on the same
dev questions:

| | Index files | Qdrant |
|---|---|---|
| Right document in the first eight, press | 142 of 144 | 140 of 144 |
| Right document in the first eight, reports | 117 of 124 | 122 of 124 |
| Time per hybrid query, press | 112 ms | 19 ms |
| Time per hybrid query, reports | 315 ms | 23 ms |
| Memory of the service | 1.7 GiB | 0.9 GiB |
| Service start | 7 s | 2 s |
| New data | Restart with new files | Visible at once |
| Passage from after the question's date | 0 | 0 |

So the choice does not change what is found, and it is made for speed and scale: the
ranking is equally good, hybrid search is 6 to 14 times faster, and the service no longer
holds the passages in memory. The times are against a server on the same machine. A
hosted cluster adds the network to each query. The full table is in
[evals/README.md](evals/README.md#the-index-files-against-qdrant).

### Switch them on

```bash
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant
docker run -d --name neo4j -p 7687:7687 -e NEO4J_AUTH=neo4j/localpassword neo4j:5-community

export VECTOR_STORE=qdrant QDRANT_URL=http://localhost:6333
export GRAPH_STORE=neo4j NEO4J_URI=bolt://localhost:7687 NEO4J_PASSWORD=localpassword
export SPECIALISTS=press,reports,insider,graph

uv run python -m disclosures.index     # sends the passages to Qdrant, only the changed ones
uv run python -m disclosures.graph     # builds the graph and loads it into Neo4j
```

Without `GRAPH_STORE` the graph specialist reads `data/graph.json`, and without
`VECTOR_STORE` the search reads the index files. The daily job keeps whichever is chosen
up to date. The tests run against both databases when `TEST_QDRANT_URL` and
`TEST_NEO4J_URI` point at servers for tests, as they do in CI.

## Run it locally

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run python -m disclosures.ingest --since 2026-08-01   # throttled, takes over an hour
uv run python -m disclosures.index                        # the reports take a while
uv run python -m disclosures.graph                        # the knowledge graph, about a second
uv run python -m pytest -q                                # 195 tests, no network or model needed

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
| `SPECIALISTS=press,reports,insider,graph` | Adds the knowledge graph specialist |
| `SEARCH_MODE` | Changes how passages are ranked |
| `WAREHOUSE=bigquery` | Queries BigQuery instead of the local SQLite file |
| `VECTOR_STORE=qdrant` | Searches the passages in Qdrant instead of the index files, with `QDRANT_URL` and `QDRANT_API_KEY` |
| `GRAPH_STORE=neo4j` | Queries the knowledge graph in Neo4j instead of the graph file, with `NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD` |
| `LLM_PROVIDER=azure` | Uses Azure OpenAI instead of Gemini, with `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY` and the deployment name in `LLM_MODEL` |

The evaluations answer with another model than the service. On a machine with a Claude
API key (`ANTHROPIC_API_KEY` or `CLAUDE_API`, in the environment or in a `.env` file, which
git ignores) they answer with Claude Haiku 5.5, with its thinking turned off so that it
replies the way the service's model does, and write to `results/claude-haiku-5-5/`.
The reason is the quota: the Gemini quota is shared by everything in the Google project,
so a long evaluation leaves the live service unable to answer. The service never reads
`.env` and keeps Gemini. `LLM_PROVIDER=google` in front of an evaluation command gives the
service's own model, which is what the deploy gate uses.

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
| The same search in Qdrant | `disclosures/cloud/vectors.py` |
| Building the knowledge graph from the store | `disclosures/graph.py` |
| The knowledge graph in memory and in Neo4j | `disclosures/cloud/graph.py` |
| The single agent | `disclosures/agents/single.py` |
| Specialists, supervisor, judge and the agent graph for `multi` | `disclosures/agents/` |
| The knowledge graph specialist | `disclosures/agents/knowledge.py` |
| Rewriting a follow-up question | `disclosures/agents/followup.py` |
| Bucket, warehouse, model, database and service-restart adapters | `disclosures/cloud/` |
| API and web client | `disclosures/app.py` |
| Daily job | `disclosures/job.py` |
| Questions, grading, comparison, audit and simulated users | `evals/` |
| Saved answers and grades of every run | `results/` |
| Terraform for Google Cloud | `infra/` |

Only `disclosures/cloud/` imports a cloud SDK or a database client. Moving to another
cloud or another database means adding an implementation there and rewriting `infra/`.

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
  they are old. With Qdrant and Neo4j the job writes to the databases and the running
  service sees the new data at once, with no restart.
- **Qdrant and Neo4j.** Both are hosted outside Google Cloud. Create a Qdrant Cloud
  cluster and a Neo4j Aura database, set `vector_store`, `qdrant_url`, `graph_store`,
  `neo4j_uri` and `specialists` in `terraform.tfvars`, apply, and add the API key and the
  password to the two secrets Terraform created (the commands are in `infra/stores.tf`).
  The next ingestion run fills both databases.
- **Limits and cost.** The service runs one instance and answers six questions per minute
  per address and 50 per day (`DAILY_QUESTION_CAP`). A question on the web page runs both
  designs and counts once. Each design costs about 0.4 cents in tokens, so a question
  there costs about twice that. Every answer is logged as one JSON line that feeds a
  dashboard.

## Status and limits

Deployed on Cloud Run through GitHub Actions. The live page answers every question with
both designs.

- **Measured with a stand-in model.** Every figure in this file is from Claude Haiku 5.5
  with its thinking turned off. The live service answers with `gemini-3.5-flash-lite`, and
  the two have not been compared on the same questions. A stronger model could change
  which design wins.
- **One period.** The data and the questions cover August to November 2026.
- **Model-written questions.** Claude wrote the questions and did the hand grading, and
  Claude models audited both. An error that all of them share would not be found.
- **Names.** A middle name can hide a person: a search for "Karl Åberg" does not find
  "Karl Gunnar Åberg". The knowledge graph holds both spellings as one person, but only
  the `graph` specialist reads it.
- **Buybacks.** A company's own share buyback is in a press release, but both designs
  often look for it in the insider register only.
- **Graph not shown to help.** With the knowledge graph both designs were right slightly
  more often on dev, by too little to tell from chance. It has not been run on the
  holdout.
- **Knowledge graph.** It is built by rules from names and headlines. It does not read
  the body of a release, so it knows that a company announced an acquisition but not of
  whom unless the headline names a listed company. People are told apart by name only.
- **Hosted databases.** Qdrant and Neo4j were run as local servers. Neither has been run
  as a hosted cluster with this project, and the live demo uses the files.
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
