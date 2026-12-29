# Confidence-aware LLM answering (API + demo)

Decides, for each question, whether an LLM answer can be **accepted**, should be **checked before use**, or should be **withheld**, and spends extra model calls only on hard questions.

```
question ─► Step 1 domain check ──(out of domain)──────────────────────────► WITHHOLD
              │ MiniLM similarity to 3,000 reference questions, best score < 0.30
              ▼
           Step 2 difficulty ──(easy: NLL ≤ ln 2)── 1 answer ──────────────► ACCEPT
              │ per-token NLL of the question (Qwen2.5-1.5B)
              ▼ hard
           5 answers from the LLM (temperature 0.7)
              ├─ Step 3 (math) arithmetic error in answer 1 ──────────────► CHECK BEFORE USE
              └─ Step 4 all 5 answers agree ── yes ─► ACCEPT   no ─► CHECK BEFORE USE
```

Both thresholds are fixed numbers, not percentiles or medians of any data set.

## Results on the 450 evaluation questions (TriviaQA, GSM8K, StrategyQA; qwen3.8-27b)

| | Answer everything | This framework |
|---|---|---|
| Questions answered (accepted) | 450 (100%) | 315 (70%) |
| Accuracy of answered questions | 77.1% | 90.8% |
| Wrong first answers caught | 0 of 103 | 74 of 103 |
| Model calls | 450 | 1,640 (vs 2,250 for 5-answer methods) |

At the same 70% coverage, word overlap reaches 87.9% and Semantic Entropy 83.4%, both with 2,250 calls
(`track2/post_review/coverage_curve.json`).

## Run

From the repository root:

```
pip install -r app/requirements.txt
uvicorn app.api:app --port 8000        # REST API, docs at http://127.0.0.1:8000/docs
python -m app.demo                     # browser demo at http://127.0.0.1:7860
python -m app.test_replay              # regression test, must print PASS
```

Backends (set `FRAMEWORK_BACKEND`):

- `live` – MiniLM and Qwen2.5-1.5B run locally (GPU if available); answers come from Groq (`GROQ_API_KEY` in `.env`).
- `replay` – saved embeddings, NLL and answers for the 450 evaluation questions; no GPU, key or internet needed.
- `auto` (default) – live, falling back to replay if a model or the key is missing.

## API

`POST /ask` with `{"question": "..."}` returns the decision, the answer, the reason, every step's values,
model calls, tokens and latency. `GET /stats` totals all requests from `app/requests_log.jsonl`
(decisions, model calls against always sampling 5, tokens, average latency).

## Limitations

- The difficulty score is how predictable the question's wording is to a small model, not the answering model's own confidence; within a domain it is a weak signal (AUROC 0.53–0.56).
- In live mode a question routed to the wrong domain gets that domain's answer format.
- Thresholds were evaluated on one model and three datasets.
