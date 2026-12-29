# Load test

This file exists on the `load` branch only. The branch adds a load test of the service to
what is on `main`:

| Part | Where |
|---|---|
| The load test, with a stand-in for the model | `evals/load.py` |
| Image and script for running it against test services on Cloud Run | `evals/Dockerfile.load`, `scripts/load-test.sh` |
| A faster keyword search, which the first local runs showed was needed | `Keywords` in `disclosures/retrieve.py` |
| Saved runs | `results/load-*.json` |

The faster keyword search gives the same scores as before. It brings a keyword search from
0.1 to 0.3 seconds down to 0.001 to 0.003, and a hybrid search down to 0.03 to 0.04. The
search table in `evals/README.md` still shows the times from before. With the three tests
added here, `uv run python -m pytest -q` runs 121 tests.

The language model limits how many questions can be answered long before the service
does, so a load test against the real model would measure the model. `evals/load.py`
swaps the model for a stand-in that waits as long as a real call takes and then calls the
real search tools and the trade table. The wait is 1.8 seconds per call for `single` and
1.4 for `multi`, which gives the answer times measured with the real model. The service
ran locally on one core and 4 GB, its size on Cloud Run. Simulated users asked dev
questions, each again as soon as it had its answer, for a minute per step.

Answers per second, with the median time of an answer in brackets:

| Users at once | single, before | single, after | multi, before | multi, after |
|---|---|---|---|---|
| 1 | 0.22 (4.6 s) | 0.25 (4.0 s) | 0.12 (8.3 s) | 0.14 (7.3 s) |
| 2 | 0.37 (5.2 s) | 0.49 (4.0 s) | 0.22 (9.0 s) | 0.27 (7.3 s) |
| 4 | 0.64 (5.7 s) | 0.94 (4.1 s) | 0.41 (8.8 s) | 0.49 (7.4 s) |
| 8 | 0.87 (8.7 s) | 1.83 (4.1 s) | 0.64 (12.0 s) | 0.98 (7.5 s) |
| 16 | 0.81 (17.7 s) | 2.72 (5.7 s) | 0.79 (18.0 s) | 1.73 (8.4 s) |
| 32 | 0.84 (33.4 s) | 2.98 (10.7 s) | 0.76 (37.1 s) | 2.23 (14.2 s) |

- **Before: a ceiling of 0.85 answers a second,** reached at 8 users, the number Cloud Run
  lets into one instance at once. More users only made everyone wait longer.
- **The cause was the keyword ranking.** The BM25 library looked every query word up in
  every one of the 82 000 passages, in Python, on the core all requests share: 55 ms per
  search in the press index and 206 ms in the reports index.
- **The fix is a list per word of the passages that hold it** (`Keywords` in
  `disclosures/retrieve.py`). Scoring now takes 0.4 and 1.0 ms. The scores equal the
  library's to 14 decimals, and every number in the search table above is unchanged on
  all 268 dev questions.
- **After: 8 users get 1.8 answers a second from `single` with no added wait,** about
  6 600 answers an hour. The core fills up near 3 answers a second. `multi` gives half as
  many answers per user, since each of its answers takes almost twice as long.
- **A jump from 2 to 32 users and back failed no request.** The median answer took 11
  seconds (`single`) and 16 seconds (`multi`) during the jump and was back to normal right
  after it. Memory peaked at 2.0 and 2.2 GB of the 4 GB.

- **An hour at 8 users held steady.** `single` gave 6 383 answers, 1.77 a second, with
  none failed, a median of 4.4 seconds and a 95th percentile of 5.3. Memory stayed at
  1.85 GB from the fifth minute to the last.

`scripts/load-test.sh` runs the same ramp on Cloud Run: it deploys the stand-in service
as two test services of the live service's size (one core, 4 GB, 8 requests at a time, one
instance) with BigQuery as the trade table, and deletes them afterwards. Answers per
second, with the median time the user waited in brackets:

| Users at once | single, 25 Dec | single, 27 Dec afternoon | single, 27 Dec evening | multi, 25 Dec | multi, 27 Dec |
|---|---|---|---|---|---|
| 1 | 0.25 (4.0 s) | 0.25 (4.0 s) | 0.25 (4.0 s) | 0.14 (7.3 s) | 0.13 (7.5 s) |
| 2 | 0.49 (4.0 s) | 0.49 (4.1 s) | 0.48 (4.2 s) | 0.27 (7.4 s) | 0.25 (7.4 s) |
| 4 | 0.61 (7.0 s) | 0.96 (4.0 s) | 0.72 (5.9 s) | 0.54 (7.4 s) | 0.50 (7.6 s) |
| 8 | 0.56 (12.9 s) | 1.78 (4.3 s) | 0.67 (11.8 s) | 1.00 (7.8 s) | 0.96 (8.1 s) |
| 16 | 0.61 (12.5 s) | 1.80 (8.6 s) | 0.57 (27.1 s) | 1.00 (15.3 s) | 0.98 (15.2 s) |
| 32 | 0.63 (12.5 s) | 1.84 (16.3 s) | 0.58 (52.3 s) | 1.02 (16.1 s) | 1.01 (29.8 s) |

- **The service behaves on Cloud Run as it does locally.** In every run, at every load, an
  answer took 4.0 seconds inside the service for `single` and 7.5 for `multi`, as with one
  user. BigQuery in place of the local table made no difference.
- **With 8 requests let in at a time, the ceiling is 8 divided by the answer time:** 1.8
  answers a second for `single` (the afternoon run, equal to the local figure) and 1.0 for
  `multi` (both runs). Past 8 users the rest wait in Cloud Run's queue.
- **Two of the three `single` runs stopped at 0.6 answers a second, and the cause is not
  found.** The settings and the image were the same. The service's log shows what
  happened: Cloud Run handed it two or three requests at a time, never more than five,
  where it handed over eight in the afternoon run, while the event loop was free and each
  answer still took 4.0 seconds. The waiting was in front of the service. `multi` was
  given eight at a time in both of its runs.
- **What Cloud Run does with the requests it holds back also varied.** On 25 December it
  turned them away with status 429 after about ten seconds (6 of 45 at 8 users, 323 of 367
  at 32). On 27 December it failed none and let them wait, up to about a minute.
- **A jump from 2 to 32 users and back** gave the same picture: no failed request for
  `multi` on 27 December with a median wait of 30 seconds during the jump, and normal
  times right after it in every run.

For the live service this means: one instance answers 0.6 to 1.8 questions a second with
`single`, far more than the model's daily capacity or the limit of 50 questions a day
allows, so the unexplained difference costs nothing today. It has to be found before the
service is sized for real traffic. The first thing to try is CPU that is always allocated
(`--no-cpu-throttling`), since the test services had CPU only while a request was in.

What this test does not show: anything about the model. The stand-in calls each search
tool once per question, where a real model calls between one and several. The cloud runs
were sent from one machine on a home connection.
