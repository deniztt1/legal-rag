# Turkish Legal Research Assistant

Ask a question about Turkish law in Turkish. The assistant answers with the
**kanun + madde** behind every claim, and refuses when the laws it has do not
support an answer.

Covered laws: Anayasa, TMK, TBK, TCK, CMK, HMK, İYUK (from mevzuat.gov.tr).

> Status: working end to end. On 35 eval questions it cites the right madde 97% of the time,
> refuses 4/4 out-of-scope questions, never shows an invented citation, at ~$0.004 per question.

## Layout

| Path | What |
|---|---|
| `db/schema.sql` | Tables: `laws`, `articles` (one row per madde, keyword + vector index) |
| `ingest/html_to_text.py` | mevzuat.gov.tr HTML → plain text |
| `ingest/parse_law.py` | Law text → one JSON record per madde |
| `ingest/load_db.py` | Load parsed maddeler into Postgres |
| `ingest/embed.py` | bge-m3 embedding for every madde (GPU if available) |
| `search/retrieve.py` | Keyword search and vector search |
| `search/compare.py` | Compare both on example questions |
| `search/hybrid.py` | Main search: citation lookup + (weighted) RRF |
| `answer/pipeline.py` | Search → LLM answer → citation check → retry/refuse |
| `answer/citation_checker.py` | Code check: only given sources cited, every sentence cited |
| `ask.py` | Ask from the terminal |
| `api/app.py` | HTTP API: `/ask`, `/search`, `/health` |
| `evals/run_retrieval.py`, `evals/run_answers.py` | The evals |
| `evals/public/` | Eval questions anyone can rerun |
| `evals/private/` | Exam questions (copyrighted): git-ignored, never committed |
| `docs/decision-log.md` | Every design decision and why |

## Setup

```
python -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128   (GPU version first)
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env          (then fill in DATABASE_URL)
.venv\Scripts\python db/apply_schema.py
.venv\Scripts\python ingest/ingest_all.py --load
.venv\Scripts\python ingest/embed.py
```

## Ask a question

```
.venv\Scripts\python ask.py "Kiracı ev sahibine en fazla kaç aylık depozito verebilir?"
```

## Run the API

```
.venv\Scripts\uvicorn api.app:app --port 8000
```

Then open http://localhost:8000/docs to try it in the browser.

| Endpoint | What it does | Cost |
|---|---|---|
| `GET /health` | Database reachable, which embedding model | free |
| `POST /search` `{"question": "...", "k": 5}` | Maddeler only, no LLM | free |
| `POST /ask` `{"question": "..."}` | Full answer with checked citations | ~$0.004 |

A refusal is a normal `200` answer with `"refused": true`; `502` means the LLM API failed.

## Run the evals

```
.venv\Scripts\python evals/run_retrieval.py   # search only: hit@1, hit@5, MRR
.venv\Scripts\python evals/run_answers.py     # whole assistant: correct citation, refusals, cost
```

## Run the tests

```
python -m unittest discover -s tests
```
