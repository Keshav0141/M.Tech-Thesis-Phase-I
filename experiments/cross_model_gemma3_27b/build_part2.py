"""Builds experiments/cross_model_gemma3_27b/gemma3_27b_t07_part2.ipynb.

Contains ONLY the remaining questions not yet fully completed in
logs/post_review/gen_gemma3_27b_t0.7_part1.jsonl (16 math + 150 reasoning = 166 Qs, 830 samples).
Identical model/settings as part 1 (unsloth/gemma-3-27b-it-bnb-4bit, T=0.7, eager, float16).
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import config  # noqa: E402


def main():
    p1 = ROOT / "logs/post_review/gen_gemma3_27b_t0.7_part1.jsonl"
    per_q = collections.defaultdict(set)
    for line in p1.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") == "ok":
            per_q[r["question_id"]].add(int(r["sample_id"]))
    done_q = {q for q, s in per_q.items() if len(s) == 5}

    ds = json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))
    remaining = [
        {
            "question_id": q["question_id"],
            "category": q["category"],
            "question_text": q["question_text"],
        }
        for q in ds
        if q.get("validation_status") != "rejected" and q["question_id"] not in done_q
    ]
    print(f"Done={len(done_q)}, Remaining={len(remaining)}, by_cat={collections.Counter(q['category'] for q in remaining)}")

    # Reuse the exact template of build_notebook.py, swapping payload + output filename
    base_nb = json.loads((HERE / "gemma3_27b_t07.ipynb").read_text(encoding="utf-8"))
    nb = json.loads(json.dumps(base_nb))
    nb["cells"][0]["source"] = [
        "# Cross-Model Evaluation (Part 2): Google `gemma-3-27b-it` at `T = 0.7`\n",
        "\n",
        f"- Remaining questions: **{len(remaining)}** (`n = 5` samples each = **{len(remaining)*5}** samples)\n",
        "- Part 1 (`gen_gemma3_27b_t0.7_part1.jsonl`) already completed `284` questions (`150` factual + `134` math = `1,420` samples)\n",
        "- Identical settings: `unsloth/gemma-3-27b-it-bnb-4bit`, `temperature = 0.7`, `top_p = 1.0`, `eager`, `float16`\n",
        "- Output: `/kaggle/working/gen_gemma3_27b_t0.7_part2.jsonl`\n",
    ]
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
    nb["cells"][2]["source"] = [line + "\n" for line in data_code.splitlines()]
    nb["cells"][3]["source"] = [
        line.replace("gen_gemma3_27b_t0.7.jsonl", "gen_gemma3_27b_t0.7_part2.jsonl")
        for line in nb["cells"][3]["source"]
    ]
    out_nb = HERE / "gemma3_27b_t07_part2.ipynb"
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out_nb} ({out_nb.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
