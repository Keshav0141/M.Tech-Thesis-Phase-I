"""Builds experiments/t09_kaggle/qwen38_27b_t09.ipynb with the 274 remaining T=0.9 questions.

Reads config.py, track2/post_review/hard_questions_v2.json, and logs/post_review/gen_t0.9.jsonl
(read-only) so the Kaggle notebook is 100% self-contained (no separate dataset upload needed).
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
    hq = json.loads((ROOT / "track2/post_review/hard_questions_v2.json").read_text(encoding="utf-8"))
    done_ids = set()
    log_p = ROOT / "logs/post_review/gen_t0.9.jsonl"
    if log_p.exists():
        for line in log_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "ok":
                done_ids.add(r["question_id"])

    # Keep only questions that do NOT have all 5 samples logged
    per_q = {}
    if log_p.exists():
        for line in log_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status") == "ok":
                per_q.setdefault(r["question_id"], set()).add(int(r["sample_id"]))
    remaining = [
        {
            "question_id": q["question_id"],
            "category": q["category"],
            "question_text": q["question_text"],
        }
        for q in hq
        if len(per_q.get(q["question_id"], set())) < 5
    ]

    print(f"Total HQ={len(hq)}, fully done={len(hq)-len(remaining)}, remaining={len(remaining)}")

    cell_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Qwen3.8-27B Temperature 0.9 Completion (Kaggle GPU T4 x2)\n",
            "\n",
            f"- Remaining hard questions: **{len(remaining)}** (`n = 5` samples each = **{len(remaining)*5}** samples)\n",
            "- Model: `unsloth/Qwen3.8-27B-unsloth-bnb-4bit` (4-bit NF4, `float16` compute on T4, `enable_thinking=False`)\n",
            "- Sampling: `temperature = 0.9`, `top_p = 1.0`, `do_sample = True`\n",
            "- Output: `/kaggle/working/gen_t0.9_kaggle.jsonl` (flushed after every question, same schema as `logs/post_review/gen_t0.9.jsonl`)\n",
            "- Provenance tag: `provider = \"kaggle-t4x2\"` (kept explicitly distinct from Groq samples)\n",
        ],
    }

    cell_install = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "!nvidia-smi\n",
            "!pip install -q -U transformers accelerate bitsandbytes safetensors sentencepiece\n",
            "import torch, transformers, bitsandbytes, accelerate\n",
            "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'n_gpu:', torch.cuda.device_count())\n",
            "print('transformers:', transformers.__version__, 'bnb:', bitsandbytes.__version__)\n",
        ],
    }

    data_payload = {
        "CATEGORY_INSTRUCTIONS": config.CATEGORY_INSTRUCTIONS,
        "MAX_TOKENS_BY_CATEGORY": config.MAX_TOKENS_BY_CATEGORY,
        "QUESTIONS": remaining,
    }
    data_code = (
        "import json\n"
        f"PAYLOAD = json.loads({json.dumps(json.dumps(data_payload, ensure_ascii=False))})\n"
        "CATEGORY_INSTRUCTIONS = PAYLOAD['CATEGORY_INSTRUCTIONS']\n"
        "MAX_TOKENS_BY_CATEGORY = PAYLOAD['MAX_TOKENS_BY_CATEGORY']\n"
        "QUESTIONS = PAYLOAD['QUESTIONS']\n"
        "from collections import Counter\n"
        "print('Loaded questions:', len(QUESTIONS), Counter(q['category'] for q in QUESTIONS))\n"
    )
    cell_data = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in data_code.splitlines()],
    }

    load_code = """import re, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
try:
    from transformers import AutoModelForImageTextToText
except Exception:
    AutoModelForImageTextToText = None

MODEL_ID = "unsloth/Qwen3.8-27B-unsloth-bnb-4bit"
TEMPERATURE = 0.9
N_SAMPLES = 5
OUT_PATH = Path("/kaggle/working/gen_t0.9_kaggle.jsonl")
RUN_ID = uuid.uuid4().hex[:12]

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

n_gpu = torch.cuda.device_count()
max_memory = {i: "13GiB" for i in range(n_gpu)} if n_gpu >= 2 else None
load_kwargs = dict(
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
    low_cpu_mem_usage=True,
)
if max_memory:
    load_kwargs["max_memory"] = max_memory

try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
    loader_used = "AutoModelForCausalLM"
except Exception as e1:
    print(f"AutoModelForCausalLM failed ({type(e1).__name__}: {e1}); trying AutoModelForImageTextToText")
    if AutoModelForImageTextToText is None:
        raise
    model = AutoModelForImageTextToText.from_pretrained(MODEL_ID, **load_kwargs)
    loader_used = "AutoModelForImageTextToText"

model.eval()
print(f"Loaded {MODEL_ID} via {loader_used} in {time.time() - t0:.1f}s")
for i in range(n_gpu):
    alloc = torch.cuda.memory_allocated(i) / (1024**3)
    tot = torch.cuda.get_device_properties(i).total_memory / (1024**3)
    print(f"  GPU {i}: {alloc:.2f} / {tot:.2f} GiB allocated")

def format_prompt(system_text: str, user_text: str) -> str:
    msgs = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    for kwargs in (
        {"enable_thinking": False},
        {"chat_template_kwargs": {"enable_thinking": False}},
        {},
    ):
        try:
            return tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, **kwargs
            )
        except TypeError:
            continue
    raise RuntimeError("apply_chat_template failed for all kwargs")

def clean_text(raw: str) -> str:
    s = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    return s

# Quick sanity check before main loop
_p = format_prompt(CATEGORY_INSTRUCTIONS["factual"], "What is the capital of France?")
print("Sanity prompt tail:", repr(_p[-160:]))
_inp = tokenizer([_p], return_tensors="pt").to(model.device)
with torch.inference_mode():
    _out = model.generate(
        **_inp, max_new_tokens=48, do_sample=True, temperature=TEMPERATURE, top_p=1.0,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )
_gen = _out[0, _inp["input_ids"].shape[1]:]
print("Sanity output:", repr(clean_text(tokenizer.decode(_gen, skip_special_tokens=True))))
"""
    cell_load = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in load_code.splitlines()],
    }

    gen_code = """import json

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def load_completed_samples(path: Path):
    done = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add((r["question_id"], int(r["sample_id"])))
            except Exception:
                continue
    return done

def generate_samples(prompt: str, max_new_tokens: int, n_return: int):
    inp = tokenizer([prompt], return_tensors="pt").to(model.device)
    prompt_len = int(inp["input_ids"].shape[1])
    with torch.inference_mode():
        out = model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=TEMPERATURE,
            top_p=1.0,
            num_return_sequences=n_return,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    results = []
    for row in out:
        gen_ids = row[prompt_len:]
        # Count generated non-pad tokens (exclude trailing pad after eos)
        if tokenizer.eos_token_id is not None:
            eos_pos = (gen_ids == tokenizer.eos_token_id).nonzero(as_tuple=False)
            if len(eos_pos) > 0:
                first_eos = int(eos_pos[0].item())
                gen_ids = gen_ids[:first_eos]
                finish_reason = "stop"
            else:
                finish_reason = "length" if len(gen_ids) >= max_new_tokens else "stop"
        else:
            finish_reason = "length" if len(gen_ids) >= max_new_tokens else "stop"
        raw = tokenizer.decode(gen_ids, skip_special_tokens=True)
        txt = clean_text(raw)
        comp_tok = int(len(gen_ids))
        results.append((txt, comp_tok, prompt_len, finish_reason))
    return results

completed = load_completed_samples(OUT_PATH)
print(f"Resuming from {len(completed)} existing samples in {OUT_PATH}")
start_all = time.time()
made = 0

with OUT_PATH.open("a", encoding="utf-8") as fout:
    for qi, q in enumerate(QUESTIONS, start=1):
        qid = q["question_id"]
        cat = q["category"]
        missing_ids = [s for s in range(N_SAMPLES) if (qid, s) not in completed]
        if not missing_ids:
            continue
        system = CATEGORY_INSTRUCTIONS[cat]
        max_tokens = int(MAX_TOKENS_BY_CATEGORY[cat])
        prompt = format_prompt(system, q["question_text"])
        qt0 = time.time()
        try:
            outs = generate_samples(prompt, max_tokens, len(missing_ids))
        except RuntimeError as err:
            if "out of memory" in str(err).lower():
                torch.cuda.empty_cache()
                print(f"  OOM batched on {qid}; falling back to sequential")
                outs = [generate_samples(prompt, max_tokens, 1)[0] for _ in missing_ids]
            else:
                raise
        dt = time.time() - qt0
        for sid, (txt, comp_tok, prompt_tok, finish_reason) in zip(missing_ids, outs):
            rec = {
                "run_id": RUN_ID,
                "status": "ok",
                "question_id": qid,
                "category": cat,
                "provider": "kaggle-t4x2",
                "model_name": MODEL_ID,
                "sample_id": sid,
                "response_text": txt,
                "finish_reason": finish_reason,
                "timestamp": utc_now(),
                "token_usage": {
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": comp_tok,
                    "total_tokens": prompt_tok + comp_tok,
                    "reasoning_tokens": None,
                },
                "parameters": {
                    "temperature": TEMPERATURE,
                    "top_p": 1.0,
                    "max_tokens": max_tokens,
                    "enable_thinking": False,
                    "instruction": system,
                },
                "latency_s": round(dt / len(missing_ids), 3),
                "attempts": 1,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\\n")
            completed.add((qid, sid))
            made += 1
        fout.flush()
        elapsed = time.time() - start_all
        rate = qi / max(elapsed, 1e-6)
        eta_min = (len(QUESTIONS) - qi) / max(rate, 1e-6) / 60.0
        print(f"[{qi:3d}/{len(QUESTIONS)}] {qid:14s} ({cat:9s}) {dt:5.1f}s | saved={len(completed):4d} | elapsed={elapsed/60:5.1f}m | ETA={eta_min:5.1f}m")

print(f"DONE: made={made}, total_saved={len(completed)}, elapsed={(time.time()-start_all)/60:.1f} min")
"""
    cell_gen = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in gen_code.splitlines()],
    }

    verify_code = """from collections import Counter
rows = [json.loads(l) for l in OUT_PATH.open(encoding="utf-8") if l.strip()]
by_cat = Counter(r["category"] for r in rows)
fin = Counter(r["finish_reason"] for r in rows)
uq = len({r["question_id"] for r in rows})
print(f"Total rows: {len(rows)} | unique questions: {uq} | by_cat: {dict(by_cat)} | finish_reason: {dict(fin)}")
print("Sample row:", rows[0]["question_id"], repr(rows[0]["response_text"][:200]))
"""
    cell_verify = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in verify_code.splitlines()],
    }

    nb = {
        "cells": [cell_md, cell_install, cell_data, cell_load, cell_gen, cell_verify],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_nb = HERE / "qwen38_27b_t09.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_nb} ({out_nb.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
