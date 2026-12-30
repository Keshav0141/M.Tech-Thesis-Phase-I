"""Builds experiments/cross_model_gemma4_31b/gemma4_31b_t07.ipynb.

Runs n=5 samples at winning temperature T = 0.7 on ALL 450 evaluation questions
(2,250 total calls) for google/gemma-4-31b (free on Google AI Studio as gemma-4-31b-it
and OpenRouter :free as google/gemma-4-31b-it:free) via Kaggle Benchmarks CPU proxy.

Output: /kaggle/working/gen_gemma4_31b_t0.7.jsonl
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
            "# Free-API Model #3: `google/gemma-4-31b` at `T = 0.7` (Kaggle Benchmarks CPU)\n",
            "\n",
            "- Dataset: **all 450 evaluation questions** (150 factual, 150 math, 150 reasoning)\n",
            "- Samples: **`n = 5` per question** (`2,250` calls total, `temperature = 0.7`)\n",
            "- Free external APIs: Google AI Studio (`gemma-4-31b-it`) & OpenRouter (`google/gemma-4-31b-it:free`)\n",
            "- Zero GPU quota used! Output: `/kaggle/working/gen_gemma4_31b_t0.7.jsonl`\n",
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

MODEL_ID = "google/gemma-4-31b"
assert MODEL_ID in kbench.llms, f"{MODEL_ID} not in kbench.llms"
llm = kbench.llms[MODEL_ID]

OUT_PATH = Path("/kaggle/working/gen_gemma4_31b_t0.7.jsonl")
RUN_ID = uuid.uuid4().hex[:12]
TEMPERATURE = 0.7
N_SAMPLES = 5
WORKERS = 14

_sig = inspect.signature(llm.prompt)
print("llm.prompt signature:", _sig)
_params = set(_sig.parameters.keys())
HAS_VAR_KW = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig.parameters.values())

def call_one(q: dict, sid: int):
    qid, cat = q["question_id"], q["category"]
    system = CATEGORY_INSTRUCTIONS[cat]
    max_tok = int(MAX_TOKENS_BY_CATEGORY[cat])
    full_prompt = f"{system}\\n\\n{q['question_text']}"
    kw = {}
    if HAS_VAR_KW or "temperature" in _params:
        kw["temperature"] = TEMPERATURE
    if "reasoning" in _params:
        kw["reasoning"] = "none"

    last_err = None
    for attempt, delay in enumerate((0, 5, 15, 40, 90), start=1):
        if delay:
            time.sleep(delay)
        t0 = time.time()
        try:
            with kbench.chats.new(f"g4_31b_{qid}_{sid}"):
                r = llm.prompt(full_prompt, **kw)
            txt = r if isinstance(r, str) else getattr(r, "text", str(r))
            return {
                "run_id": RUN_ID,
                "status": "ok",
                "question_id": qid,
                "category": cat,
                "provider": "kaggle-benchmarks",
                "model_name": MODEL_ID,
                "sample_id": sid,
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
            if "reasoning" in msg and ("unsupported" in msg or "invalid" in msg or "unexpected" in msg):
                kw.pop("reasoning", None)
            elif "unexpected keyword" in msg or ("temperature" in msg and "unsupported" in msg):
                kw.clear()
            elif "403" in msg or "quota" in msg:
                break
    return {
        "run_id": RUN_ID,
        "status": "failed",
        "question_id": qid,
        "category": cat,
        "provider": "kaggle-benchmarks",
        "model_name": MODEL_ID,
        "sample_id": sid,
        "response_text": "",
        "error": f"{type(last_err).__name__}: {last_err}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

done = set()
if OUT_PATH.exists():
    for l in OUT_PATH.open(encoding="utf-8"):
        if l.strip():
            try:
                r = json.loads(l)
                if r.get("status") == "ok":
                    done.add((r["question_id"], int(r["sample_id"])))
            except Exception:
                pass

tasks = [(q, s) for q in QUESTIONS for s in range(N_SAMPLES) if (q["question_id"], s) not in done]
print(f"Resuming from {len(done)} done | remaining calls: {len(tasks)} | WORKERS={WORKERS}")

lock = Lock()
t_start = time.time()
ok_n = fail_n = 0
with OUT_PATH.open("a", encoding="utf-8") as fout:
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(call_one, q, s) for q, s in tasks]
        for i, fut in enumerate(as_completed(futs), start=1):
            rec = fut.result()
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\\n")
                fout.flush()
            if rec["status"] == "ok":
                ok_n += 1
            else:
                fail_n += 1
            if i == 25 or i % 100 == 0 or i == len(tasks):
                el = time.time() - t_start
                rate = i / max(el, 1e-6)
                eta = (len(tasks) - i) / max(rate, 1e-6) / 60.0
                print(f"  [{i:4d}/{len(tasks)}] ok={ok_n} fail={fail_n} elapsed={el/60:5.1f}m ETA={eta:5.1f}m")

rows = [json.loads(l) for l in OUT_PATH.open(encoding="utf-8") if l.strip()]
ok_rows = [r for r in rows if r["status"] == "ok"]
print(f"\\nDONE: total={len(rows)} ok={len(ok_rows)} fail={len(rows)-len(ok_rows)} unique_q={len({r['question_id'] for r in ok_rows})} empty={sum(not r['response_text'].strip() for r in ok_rows)}")
print("by_cat:", Counter(r["category"] for r in ok_rows))
for cat in ("factual", "math", "reasoning"):
    ex = next((r for r in ok_rows if r["category"] == cat), None)
    if ex:
        print(f"Sample {cat}:", ex["question_id"], repr(ex["response_text"][:160]))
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
    out = HERE / "gemma4_31b_t07.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
