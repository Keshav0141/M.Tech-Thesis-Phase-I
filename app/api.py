"""REST API for the confidence-aware answering framework.

Run:  uvicorn app.api:app --port 8000          (from the repository root)
      FRAMEWORK_BACKEND=replay uvicorn app.api:app   to use the saved answers only
Endpoints:
  POST /ask     {"question": "..."}  -> decision, answer, reason, step details, model calls, tokens, latency
  GET  /stats   totals from app/requests_log.jsonl (decisions, calls, tokens, average latency)
  GET  /health
"""
import json
import os
from collections import Counter

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.framework import LOG_PATH, N_ANSWERS_HARD, load

app = FastAPI(title="Confidence-aware LLM answering", version="1.0")
fw = load(os.getenv("FRAMEWORK_BACKEND", "auto"))


class Ask(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok", "backend": fw.b.name}


@app.post("/ask")
def ask(body: Ask):
    try:
        return fw.ask(body.question).to_dict()
    except KeyError:
        raise HTTPException(404, "Replay backend only knows the 450 evaluation questions; use the live backend for new questions")


@app.get("/stats")
def stats():
    rows = [json.loads(l) for l in open(LOG_PATH, encoding="utf-8")] if LOG_PATH.exists() else []
    n = len(rows)
    calls = sum(r["model_calls"] for r in rows)
    answered = sum(r["decision"] != "withhold" for r in rows)
    return {"requests": n, "decisions": dict(Counter(r["decision"] for r in rows)),
            "model_calls": calls, "calls_if_always_5": N_ANSWERS_HARD * answered,
            "tokens": sum(r["tokens"] for r in rows),
            "avg_latency_s": round(sum(r["latency_s"] for r in rows) / n, 3) if n else None}
