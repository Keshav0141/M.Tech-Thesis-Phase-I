"""Builds experiments/kbench_probe/kbench_probe.ipynb.

Tiny, ultra-cheap CPU pilot (~$0.02 out of $10/day Kaggle Benchmarks AI quota):
  1. Prints exact live kbench.llms.keys() on the user's account.
  2. Tests temperature=0.7 x 5 samples on 3 questions (including a diverse trivia Q
     so we can verify temperature=0.7 actually produces varied outputs, not greedy!)
     for up to 3 target models (openai/gpt-oss-120b, google/gemma-4-31b, anthropic/claude-haiku-5-5).
  3. Saves /kaggle/working/kbench_probe_results.json cleanly.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    cell_md = {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# Kaggle Benchmarks AI Quota Probe (CPU Notebook)\n",
            "\n",
            "- Lists all live `kbench.llms.keys()` on your account\n",
            "- Tests `temperature=0.7` (`n=5` samples on 2 quick questions) on `gpt-oss-120b`, `gemma-4-31b`, and `claude-haiku-5-5` (or closest available keys)\n",
            "- Cost: **pennies** (`~$0.02` out of `$10/day` / `$100/month`); **zero GPU quota used**\n",
        ],
    }

    code = """import json, time
from pathlib import Path

import kaggle_benchmarks as kbench

keys = sorted(kbench.llms.keys())
print(f"Total live kbench.llms: {len(keys)}")
for k in keys:
    print(" ", k)

# Pick target models if present (fallback to closest family match)
targets = []
for pref in (
    "openai/gpt-oss-120b",
    "google/gemma-4-31b",
    "google/gemma-4-26b-a4b",
    "anthropic/claude-haiku-5-5",
    "anthropic/claude-haiku-4-5@20251001",
    "openai/gpt-5.4-nano-2026-03-17",
    "google/gemini-3.5-flash-lite",
):
    if pref in kbench.llms and len(targets) < 4:
        targets.append(pref)

print("\\nProbing targets:", targets)

SYS = "Answer the factual question. Respond with a short, single, unambiguous answer and no explanation. End your response with one line exactly in the form: 'Final answer: <answer>'."
TEST_QS = [
    ("factual_0001", "What sort of creature is a whirligig?"),
    ("creative_temp_check", "Name any ONE random 1990s Hollywood movie title. Final answer: <title>"),
]

results = {"all_keys": keys, "targets": targets, "runs": {}}
for mid in targets:
    print(f"\\n=== {mid} ===")
    llm = kbench.llms[mid]
    results["runs"][mid] = {}
    for qid, qtxt in TEST_QS:
        outs = []
        t0 = time.time()
        for s in range(5):
            try:
                with kbench.chats.new(f"probe_{mid}_{qid}_{s}"):
                    r = llm.prompt(f"{SYS}\\n\\n{qtxt}", temperature=0.7)
                txt = r if isinstance(r, str) else getattr(r, "text", str(r))
                outs.append(txt.strip())
            except Exception as err:
                outs.append(f"ERR: {type(err).__name__}: {err}")
        dt = time.time() - t0
        uniq = len(set(outs))
        results["runs"][mid][qid] = {"elapsed_s": round(dt, 2), "unique_of_5": uniq, "samples": outs}
        print(f"  {qid:20s} | {dt:5.1f}s | unique={uniq}/5 | samples={[o[:60] for o in outs]}")

out_p = Path("/kaggle/working/kbench_probe_results.json")
out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\\nSaved {out_p} ({out_p.stat().st_size} bytes)")
"""

    cell_code = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }

    nb = {
        "cells": [cell_md, cell_code],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = HERE / "kbench_probe.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
