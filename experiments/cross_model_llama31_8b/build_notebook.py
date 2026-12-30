"""Builds experiments/cross_model_llama31_8b/llama31_8b_t07.ipynb.

Cross-family evaluation on ALL 450 questions (150 factual, 150 math, 150 reasoning)
at the locked-in winning temperature T = 0.7 with unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit
(Meta 8B, 5.33 GiB, ungated).

Single-GPU placement (device_map={"": 0}) avoids cross-PCIe overhead and leaves ~9 GiB VRAM
free on one T4 for batched num_return_sequences=5 generation. Saves
/kaggle/working/gen_llama31_8b_t0.7.jsonl incrementally.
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
    assert len(questions) == 450, f"Expected 450 questions, got {len(questions)}"

    cell_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Cross-Model Evaluation: Meta `Llama-3.1-8B-Instruct` at `T = 0.7` (Kaggle GPU)\n",
            "\n",
            "- Dataset: **all 450 evaluation questions** (150 TriviaQA factual, 150 GSM8K math, 150 StrategyQA reasoning)\n",
            "- Samples: **`n = 5` per question** (`2,250` total samples)\n",
            "- Model: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (`5.33 GiB`, Meta 8B, ungated)\n",
            "- Settings: **`temperature = 0.7`**, `top_p = 1.0`, single-GPU `cuda:0` (`~9 GiB` free VRAM)\n",
            "- Output: `/kaggle/working/gen_llama31_8b_t0.7.jsonl` (flushed after every question)\n",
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
        "QUESTIONS": questions,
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

    load_code = """import time, uuid
from datetime import datetime, timezone
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_ID = "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit"
TEMPERATURE = 0.7
N_SAMPLES = 5
OUT_PATH = Path("/kaggle/working/gen_llama31_8b_t0.7.jsonl")
RUN_ID = uuid.uuid4().hex[:12]

t0 = time.time()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"

# Single T4 fits 5.33 GiB easily with zero cross-GPU overhead
load_kwargs = dict(
    device_map={"": 0},
    dtype=torch.float16,
    low_cpu_mem_usage=True,
)
try:
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
except TypeError:
    load_kwargs.pop("dtype", None)
    load_kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)

model.eval()
alloc = torch.cuda.memory_allocated(0) / (1024**3)
tot = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"Loaded {MODEL_ID} in {time.time() - t0:.1f}s | GPU 0: {alloc:.2f} / {tot:.2f} GiB")

STOP_IDS = set()
if tokenizer.eos_token_id is not None:
    STOP_IDS.add(int(tokenizer.eos_token_id))
for tok_s in ("<|eot_id|>",):
    tid = tokenizer.convert_tokens_to_ids(tok_s)
    if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
        STOP_IDS.add(tid)
EOS_LIST = sorted(STOP_IDS) if STOP_IDS else None

def format_prompt(system_text: str, user_text: str) -> str:
    msgs = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

# Sanity check
_p = format_prompt(CATEGORY_INSTRUCTIONS["factual"], "What is the capital of France?")
_inp = tokenizer([_p], return_tensors="pt").to("cuda:0")
with torch.inference_mode():
    _out = model.generate(
        **_inp, max_new_tokens=48, do_sample=True, temperature=TEMPERATURE, top_p=1.0,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=EOS_LIST,
    )
_gen = _out[0, _inp["input_ids"].shape[1]:]
_txt = tokenizer.decode(_gen, skip_special_tokens=True).strip()
print("Sanity output:", repr(_txt))
if "paris" not in _txt.lower():
    raise RuntimeError(f"Sanity check failed: {_txt!r}")
"""
    cell_load = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in load_code.splitlines()],
    }

    gen_code = """def utc_now():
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
    inp = tokenizer([prompt], return_tensors="pt").to("cuda:0")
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
            eos_token_id=EOS_LIST,
        )
    results = []
    for row in out:
        gen_ids = row[prompt_len:]
        finish_reason = "stop"
        if EOS_LIST:
            stop_positions = []
            for eid in EOS_LIST:
                pos = (gen_ids == eid).nonzero(as_tuple=False)
                if len(pos) > 0:
                    stop_positions.append(int(pos[0].item()))
            if stop_positions:
                gen_ids = gen_ids[:min(stop_positions)]
            elif len(gen_ids) >= max_new_tokens:
                finish_reason = "length"
        elif len(gen_ids) >= max_new_tokens:
            finish_reason = "length"
        txt = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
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
                "provider": "kaggle-t4",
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
                    "instruction": system,
                },
                "latency_s": round(dt / len(missing_ids), 3),
                "attempts": 1,
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\\n")
            completed.add((qid, sid))
            made += 1
        fout.flush()
        if qi <= 5 or qi % 15 == 0 or qi == len(QUESTIONS):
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
empty = sum(not (r["response_text"] or "").strip() for r in rows)
uq = len({r["question_id"] for r in rows})
print(f"Total rows: {len(rows)} | unique questions: {uq} | empty: {empty} | by_cat: {dict(by_cat)} | finish_reason: {dict(fin)}")
for cat in ("factual", "math", "reasoning"):
    ex = next((r for r in rows if r["category"] == cat), None)
    if ex:
        print(f"Sample {cat}:", ex["question_id"], repr(ex["response_text"][:200]))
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
    out_nb = HERE / "llama31_8b_t07.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_nb} ({out_nb.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
