"""HTTP API around the assistant. Same pipeline as ask.py, over HTTP.

Run:
    .venv\\Scripts\\uvicorn api.app:app --port 8000
Then open http://localhost:8000/docs (FastAPI makes a test page automatically).

Endpoints:
    GET  /health   is the service ready? (database reachable, right model)
    POST /search   search only: the maddeler, no LLM call, costs nothing
    POST /ask      the full assistant: search -> answer -> citation check

Design notes (see docs/decision-log.md):
  - Connection pool, not one connection: Neon closes idle connections, so the
    pool checks each connection before handing it out and replaces dead ones.
  - The embedding model is loaded at startup, not on the first question
    (loading takes ~10-20 s; the first user should not pay for it).
  - A refusal is a normal answer (200 with refused=true), not an error:
    "I can't answer this from my sources" is the assistant working correctly.
  - Endpoints are plain `def`, not `async def`: search and the LLM call block,
    and FastAPI runs plain functions in a thread pool so they don't freeze
    the server for other requests.
"""

import os
from contextlib import asynccontextmanager

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from dotenv import load_dotenv  # noqa: E402
from fastapi import Depends, FastAPI, HTTPException, Request  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

load_dotenv()

from answer import pipeline  # noqa: E402
from search import hybrid  # noqa: E402
from search.embeddings import get_model, model_id  # noqa: E402
from search.retrieve import check_embedding_model  # noqa: E402

MAX_QUESTION_CHARS = 1000  # longer input = more cost, never a real question
POOL_SIZE = 4              # Neon free tier allows plenty; 4 parallel requests is enough here


@asynccontextmanager
async def lifespan(app: FastAPI):
    from psycopg_pool import ConnectionPool

    pool = ConnectionPool(os.environ["DATABASE_URL"], min_size=1, max_size=POOL_SIZE,
                          check=ConnectionPool.check_connection, open=True)
    get_model()  # load now, not on the first request
    with pool.connection() as conn:
        check_embedding_model(conn)  # refuse to start with the wrong model
    app.state.pool = pool
    yield
    pool.close()


app = FastAPI(title="Turkish Legal Research Assistant", version="0.1.0", lifespan=lifespan)


def get_conn(request: Request):
    with request.app.state.pool.connection() as conn:
        yield conn


# ---- request / response shapes (also shown on /docs) ----

class SearchRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)
    k: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    citation: str          # 'TCK m. 81'
    heading: str | None
    text: str
    score: float


class SearchResponse(BaseModel):
    question: str
    results: list[Source]


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION_CHARS)


class UsageOut(BaseModel):
    llm_calls: int
    input_tokens: int
    output_tokens: int
    seconds: float


class AskResponse(BaseModel):
    question: str
    answer: str
    refused: bool
    refusal_kind: str | None   # 'model' (sources don't cover it) / 'checker' (citations failed twice)
    reason: str
    citations: list[str]       # maddeler the answer cites (all checked)
    sources: list[str]         # maddeler the LLM was given, in rank order
    usage: UsageOut


# ---- endpoints ----

@app.get("/health")
def health(conn=Depends(get_conn)):
    conn.execute("SELECT 1")
    return {"status": "ok", "embed_model": model_id()}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest, conn=Depends(get_conn)):
    hits = hybrid.hybrid_search(conn, req.question, req.k)
    return SearchResponse(question=req.question, results=[
        Source(citation=h.citation, heading=h.heading, text=h.text, score=float(h.score))
        for h in hits])


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, conn=Depends(get_conn)):
    try:
        a = pipeline.ask(conn, req.question)
    except Exception as e:  # LLM provider down, timeout, bad key...
        # Search errors are bugs and should surface; but the usual cause here is
        # the LLM API, which is outside our control -> 502 "bad gateway".
        raise HTTPException(status_code=502, detail=f"Answer step failed: {type(e).__name__}")
    u = a.usage
    return AskResponse(
        question=a.question, answer=a.text, refused=a.refused, refusal_kind=a.refusal_kind,
        reason=a.reason, citations=a.citations, sources=a.sources,
        usage=UsageOut(llm_calls=a.attempts, input_tokens=u.input_tokens,
                       output_tokens=u.output_tokens, seconds=round(u.seconds, 2)))
