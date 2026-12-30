"""Post-review temperature experiment: same 300 hard questions, same model, temperature 0.7 vs new runs.

0.7  = mid-review answers (results/correctness.jsonl, manual review applied)
0.3+ = logs/post_review/gen_t<T>.jsonl, graded with the same grader (no manual review; needs_review kept separate)
Label: first answer (sample 0) wrong vs ground truth. Step 4 rule unchanged: accept if all 5 extracted answers agree.
Output: track2/post_review/temperature_compare.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scoring")); sys.path.insert(0, str(ROOT))
import score_correctness as sc  # noqa: E402
from uq_common import roc_auc  # noqa: E402

sc.apply_manual_review = lambda qid, ps: (0, "")  # 0.7 overrides were written for the old answer texts
HQ = json.load(open(ROOT / "track2/post_review/hard_questions_v2.json"))
old = {json.loads(l)["question_id"]: json.loads(l) for l in open(ROOT / "results/correctness.jsonl")}


def nrm(x):
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    s = re.sub(r"[^a-z0-9 ]", " ", str(x).lower()); s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def summarise(rows, temp):
    first = {r["question_id"]: r["per_sample"][0]["label"] for r in rows}
    ans = {r["question_id"]: [nrm(p["extracted"]) for p in r["per_sample"] if p["extracted"] not in (None, "")] for r in rows}
    agree = {q: len(a) == 5 and len(set(a)) == 1 for q, a in ans.items()}
    distinct = {q: len(set(a)) + (5 - len(a)) for q, a in ans.items()}  # each missing answer counts as its own group
    lab = {q: first[q] for q in first if first[q] in ("correct", "incorrect")}
    wrong = {q: int(v == "incorrect") for q, v in lab.items()}
    held = [q for q in lab if not agree[q]]; acc = [q for q in lab if agree[q]]
    tp = sum(wrong[q] for q in held); fn = sum(wrong[q] for q in acc)
    per = [p for r in rows for p in r["per_sample"]]
    cats = Counter(r["category"] for r in rows)
    return {"temperature": temp, "questions": len(rows), "by_category": dict(cats),
            "first_answer_labels": dict(Counter(first.values())), "labelled": len(lab), "first_wrong": sum(wrong.values()),
            "first_accuracy": round(100 * (1 - sum(wrong.values()) / len(lab)), 1),
            "all_answers_accuracy": round(100 * sum(p["label"] == "correct" for p in per) / len(per), 1),
            "cut_off_answers": sum(p["finish_reason"] == "length" for p in per),
            "agree": sum(agree[q] for q in lab), "disagree": len(held),
            "TP": tp, "FP": len(held) - tp, "FN": fn, "TN": len(acc) - fn,
            "precision_correct_agree": round(100 * (len(acc) - fn) / len(acc), 1),
            "recall_wrong": round(100 * tp / max(1, sum(wrong.values())), 1),
            "auroc_distinct_answers": round(roc_auc([wrong[q] for q in lab], [distinct[q] for q in lab])[0], 3),
            "mean_distinct_answers": round(sum(distinct[q] for q in lab) / len(lab), 2)}

# answers never seen at mid-review, labelled by hand (same policy: a more specific form of the right name is correct)
MANUAL = {("factual_0026", "heart"): "incorrect",          # GT Heartbreak Hotel
          ("factual_0076", "dj alan freed"): "correct",    # GT Alan Freed
          ("factual_0093", "they are all measured in grains"): "correct",  # GT Grain
          ("factual_0001", "small water beetle"): "correct",               # GT A WATER BEETLE
          ("factual_0004", "around world in eighty days"): "correct",      # GT Around the World in 80 days
          ("factual_0028", "le canard"): "correct",                        # GT Canard ("le" = "the")
          ("factual_0074", "al"): "incorrect"}                             # GT WALLACE
MANUAL_PREFIX = {"factual_0035": "incorrect"}  # no final answer; names Edward Heath, GT Anthony Eden


def reuse_mid_review_labels(rows):
    """A needs_review answer gets the label the mid-review manual review gave the same answer text for the same question."""
    left = []
    for r in rows:
        known = {nrm(p["extracted"]): p["label"] for p in old[r["question_id"]]["per_sample"] if p["label"] in ("correct", "incorrect") and p["extracted"]}
        for p in r["per_sample"]:
            if p["label"] == "needs_review":
                if nrm(p["extracted"]) in known:
                    p["label"] = known[nrm(p["extracted"])]; p["label_source"] = "mid-review label for same answer"
                elif r["question_id"] in MANUAL_PREFIX and "heath" in nrm(p["extracted"]):
                    p["label"] = MANUAL_PREFIX[r["question_id"]]; p["label_source"] = "manual, post-review"
                elif (r["question_id"], nrm(p["extracted"])) in MANUAL:
                    p["label"] = MANUAL[(r["question_id"], nrm(p["extracted"]))]; p["label_source"] = "manual, post-review"
                else:
                    left.append((r["question_id"], r["ground_truth"], p["extracted"]))
    res["needs_review_left"] = left


res = {"rule": "Step 4: accept if all 5 answers agree; label = first answer wrong", "runs": {}}
res["runs"]["0.7"] = summarise([old[q["question_id"]] for q in HQ], 0.7)
for f in sorted((ROOT / "logs/post_review").glob("gen_t*.jsonl")):
    if "failures" in f.name:
        continue
    t = f.stem.split("_t")[1]
    by = {}
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["status"] == "ok":
            by.setdefault(r["question_id"], {})[r["sample_id"]] = r
    rows = [sc.score_question(q, [by[q["question_id"]][s] for s in sorted(by[q["question_id"]])]) for q in HQ if len(by.get(q["question_id"], {})) == 5]
    if len(rows) == len(HQ):
        reuse_mid_review_labels(rows)
        res["runs"][t] = summarise(rows, float(t))
        json.dump(rows, open(ROOT / f"track2/post_review/graded_t{t}.json", "w"), indent=1)
json.dump(res, open(Path(__file__).parent / "temperature_compare.json", "w"), indent=1)
keys = ["first_answer_labels", "first_wrong", "first_accuracy", "all_answers_accuracy", "cut_off_answers", "agree", "disagree", "TP", "FP", "FN", "TN",
        "precision_correct_agree", "recall_wrong", "auroc_distinct_answers", "mean_distinct_answers"]
for k in keys:
    print(f"{k:<26}", " | ".join(f"{t}: {r[k]}" for t, r in res["runs"].items()))
