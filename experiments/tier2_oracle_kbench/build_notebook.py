"""Builds experiments/tier2_oracle_kbench/tier2_oracle_450.ipynb.

Runs n=1 deterministic sample (temperature=0.0) on ALL 450 evaluation questions
for big Tier-2 / frontier reference models via Kaggle Benchmarks AI quota (CPU only,
zero GPU quota used, ~$1-$3 out of $10/day):
  - openai/gpt-oss-120b          (117B open-weight, existing thesis Tier-2 model)
  - google/gemini-3.8-flash      (frontier reference)
  - anthropic/claude-sonnet-5-5@default (frontier reference)

Purpose: provide full-450 Tier-2 escalation / upper-bound accuracy so our under-30B
models (Llama-3.1-8B, Qwen3.8-27B, Gemma-3-27B) + UQ gate can be evaluated at 100%
coverage (small model handles easy/confident, big LLM handles only uncertain!).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402


def main():
    ds = json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))
    questions = [
        {
            "question_id": q["question_id"],
            "category": q["category"],
            "question_text": q["question_text"],
        }
        for q in ds
        if q.get("validation_status") != "rejected"
    ]
    assert len(questions) == 450

    cell_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Full-450 Tier-2 / Frontier Reference (`n = 1`, Kaggle Benchmarks CPU)\n",
            "\n",
            "- Purpose: measure **big-LLM ceiling & Tier-2 escalation recovery** on all `450` questions for our under-`30B` models (`Llama-3.1-8B`, `Qwen3.8-27B`, `Gemma-3-27B`)\n",
            "- Models: `openai/gpt-oss-120b`, `google/gemini-3.8-flash`, `anthropic/claude-sonnet-5-5@default`\n",
            "- Calls: `450 × 1` per model (`1,350` total calls, CPU only — **zero GPU quota used**)\n",
            "- Output: `/kaggle/working/tier2_oracle_450.jsonl`\n",
        ],
    }

    payload = {
        "CATEGORY_INSTRUCTIONS": config.CATEGORY_INSTRUCTIONS,
        "MAX_TOKENS_BY_CATEGORY": config.MAX_TOKENS_BY_CATEGORY,
        "QUESTIONS": questions,
    }
    data_code = (
        "import json\n"
        f"PAYLOAD = json.loads({json.dumps(json.dumps(payload, ensure_ascii=False))})\n"
        "CATEGORY_INSTRUCTIONS = PAYLOAD['CATEGORY_INSTRUCTIONS']\n"
        "MAX_TOKENS_BY_CATEGORY = PAYLOAD['MAX_TOKENS_BY_CATEGORY']\n"
        "QUESTIONS = PAYLOAD['QUESTIONS']\n"
        "print('Loaded questions:', len(QUESTIONS))\n"
    )
    cell_data = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in data_code.splitlines()],
    }

    run_code = """import inspect, time, uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
import kaggle_benchmarks as kbench

TARGETS = [
    m for m in (
        "openai/gpt-oss-120b",
        "google/gemini-3.8-flash",
        "anthropic/claude-sonnet-5-5@default",
    )
    if m in kbench.llms
]
print("Live targets:", TARGETS)
OUT_PATH = Path("/kaggle/working/tier2_oracle_450.jsonl")
RUN_ID = uuid.uuid4().hex[:12]
TEMPERATURE = 0.0
WORKERS = 4

# Detect supported kwargs for llm.prompt (e.g. temperature, max_tokens / max_output_tokens)
_sig = inspect.signature(kbench.llms[TARGETS[0]].prompt)
print("llm.prompt signature:", _sig)
_params = set(_sig.parameters.keys())
HAS_VAR_KW = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig.parameters.values())

def call_one(llm, model_id: str, q: dict):
    qid, cat = q["question_id"], q["category"]
    system = CATEGORY_INSTRUCTIONS[cat]
    max_tok = int(MAX_TOKENS_BY_CATEGORY[cat])
    full_prompt = f"{system}\\n\\n{q['question_text']}"
    kw = {}
    if HAS_VAR_KW or "temperature" in _params:
        kw["temperature"] = TEMPERATURE
    # Prefer max_tokens / max_output_tokens only if explicitly in signature
    if "max_tokens" in _params:
        kw["max_tokens"] = max_tok
    elif "max_output_tokens" in _params:
        kw["max_output_tokens"] = max_tok

    last_err = None
    for attempt, delay in enumerate((0, 5, 15, 45), start=1):
        if delay:
            time.sleep(delay)
        t0 = time.time()
        try:
            with kbench.chats.new(f"t2_{model_id}_{qid}"):
                r = llm.prompt(full_prompt, **kw)
            txt = r if isinstance(r, str) else getattr(r, "text", str(r))
            return {
                "run_id": RUN_ID,
                "status": "ok",
                "question_id": qid,
                "category": cat,
                "provider": "kaggle-benchmarks",
                "model_name": model_id,
                "sample_id": 0,
                "response_text": (txt or "").strip(),
                "finish_reason": "stop",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "parameters": {"temperature": TEMPERATURE, "max_tokens": max_tok, "instruction": system},
                "latency_s": round(time.time() - t0, 3),
                "attempts": attempt,
            }
        except Exception as err:
            last_err = err
            msg = str(err).lower()
            # If temperature or max_tokens kwarg was rejected, strip and retry once immediately
            if "unexpected keyword" in msg or "temperature" in msg and "unsupported" in msg:
                kw.clear()
            elif "403" in msg or "quota" in msg:
                break
    return {
        "run_id": RUN_ID,
        "status": "failed",
        "question_id": qid,
        "category": cat,
        "provider": "kaggle-benchmarks",
        "model_name": model_id,
        "sample_id": 0,
        "response_text": "",
        "error": f"{type(last_err).__name__}: {last_err}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

# Load any already-completed rows for safe resume
done = set()
if OUT_PATH.exists():
    for l in OUT_PATH.open(encoding="utf-8"):
        if l.strip():
            try:
                r = json.loads(l)
                if r.get("status") == "ok":
                    done.add((r["model_name"], r["question_id"]))
            except Exception:
                pass
print(f"Resuming from {len(done)} completed rows")

lock = Lock()
with OUT_PATH.open("a", encoding="utf-8") as fout:
    for mid in TARGETS:
        llm = kbench.llms[mid]
        todo = [q for q in QUESTIONS if (mid, q["question_id"]) not in done]
        print(f"\\n=== {mid}: {len(todo)} questions ===")
        t_start = time.time()
        ok_n = fail_n = 0
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(call_one, llm, mid, q) for q in todo]
            for i, fut in enumerate(as_completed(futs), start=1):
                rec = fut.result()
                with lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\\n")
                    fout.flush()
                if rec["status"] == "ok":
                    ok_n += 1
                else:
                    fail_n += 1
                if i % 50 == 0 or i == len(todo):
                    el = time.time() - t_start
                    print(f"  [{i:3d}/{len(todo)}] ok={ok_n} fail={fail_n} elapsed={el/60:.1f}m")
        print(f"Finished {mid}: ok={ok_n}, fail={fail_n}")

rows = [json.loads(l) for l in OUT_PATH.open(encoding="utf-8") if l.strip()]
print("\\nSUMMARY by (model, status):", Counter((r["model_name"], r["status"]) for r in rows))
for mid in TARGETS:
    ex = next((r for r in rows if r["model_name"] == mid and r["status"] == "ok" and r["category"] == "factual"), None)
    if ex:
        print(f"Sample {mid}:", repr(ex["response_text"][:160]))
"""
    cell_run = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in run_code.splitlines()],
    }

    nb = {
        "cells": [cell_md, cell_data, cell_run],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = HERE / "tier2_oracle_450.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
