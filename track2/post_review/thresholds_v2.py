"""Post-review (after 17 Nov 2026): thresholds that are not percentiles/medians of a data set.

Step 1 options
  P2      mid-review rule: 2nd percentile of the reference set (for comparison only)
  M<m>    margin rule: in domain only if best domain score - second best >= m
  A<c>    absolute rule: in domain only if best domain score >= c (fixed cosine value)
Step 2 options (per-token NLL of the question under Qwen2.5-1.5B)
  MED     mid-review rule: median of the reference set per domain (for comparison only)
  LN2     fixed: hard if average per-token probability < 0.5  (NLL > ln 2)
  PPL10   fixed: hard if perplexity > 10                       (NLL > ln 10)
Steps 3-5 unchanged. Uses saved data only, no model calls.
Output: track2/post_review/thresholds_v2.json
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "track2/outputs"
K, REF, DOM = 5, "Qwen/Qwen2.5-1.5B", ["factual", "math", "reasoning"]
L = lambda f: {json.loads(l)["question_id"]: json.loads(l) for l in open(f)}
pc = {k: v for k, v in L(OUT / "pct_correct.jsonl").items() if v["split"] == "main"}
ids = sorted(pc)
qs = {q["question_id"]: q for q in json.load(open(ROOT / "data/dataset.json"))}
cor = L(ROOT / "results/correctness.jsonl")
tf = L(ROOT / "results/ngram_tfidf.jsonl")
wrong = {i: 1 - pc[i]["sample1_correct"] for i in ids}
wo = {i: tf[i]["tfidf_uncertainty"] for i in ids}

# Step 1 scores
bz = np.load(OUT / "bank_emb.npz", allow_pickle=True); BE, BD = bz["emb"], bz["domain"]
tz = np.load(OUT / "question_emb.npz", allow_pickle=True); te = dict(zip(tz["ids"], tz["emb"]))
X = np.stack([te[i] for i in ids])
TS = np.stack([np.sort(X @ BE[BD == d].T, 1)[:, -K:].mean(1) for d in DOM], 1)
srt = np.sort(TS, 1)
pred = {i: DOM[int(np.argmax(TS[n]))] for n, i in enumerate(ids)}
best = {i: float(srt[n, -1]) for n, i in enumerate(ids)}
margin = {i: float(srt[n, -1] - srt[n, -2]) for n, i in enumerate(ids)}
own = np.zeros(len(BE))
for d in DOM:
    m = BD == d; S = BE[m] @ BE[m].T; np.fill_diagonal(S, -1); own[m] = np.sort(S, 1)[:, -K:].mean(1)
p2 = {d: float(np.percentile(own[BD == d], 2)) for d in DOM}

STEP1 = {"P2": lambda i: best[i] >= p2[pred[i]]}
for m in (0.02, 0.05, 0.10):
    STEP1[f"M{m:.2f}"] = (lambda m: lambda i: margin[i] >= m)(m)
for c in (0.25, 0.30):
    STEP1[f"A{c:.2f}"] = (lambda c: lambda i: best[i] >= c)(c)

# Step 2 scores
tn = pd.read_csv(OUT / "question_nll.csv"); tn = tn[tn.ref_model == REF].set_index("question_id").mean_nll.to_dict()
med = pd.read_csv(OUT / "bank_nll.csv").groupby("domain").mean_nll.median().to_dict()
STEP2 = {"MED": lambda i: tn[i] > med[pred[i]], "LN2": lambda i: tn[i] > np.log(2), "PPL10": lambda i: tn[i] > np.log(10)}


def nrm(x):
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    s = re.sub(r"[^a-z0-9 ]", " ", str(x).lower()); s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


agree = {i: (lambda a: len(a) == 5 and len(set(a)) == 1)([nrm(p["extracted"]) for p in cor[i]["per_sample"] if p["extracted"] not in (None, "")]) for i in ids}


def run(s1, s2):
    ind = [i for i in ids if STEP1[s1](i)]; out = [i for i in ids if i not in set(ind)]
    hard = [i for i in ind if STEP2[s2](i)]; easy = [i for i in ind if i not in set(hard)]
    dis = [i for i in hard if not agree[i]]
    held = out + dis; acc = [i for i in ids if i not in set(held)]
    tp = sum(wrong[i] for i in held); fn = sum(wrong[i] for i in acc)
    wo_top = sorted(ids, key=lambda i: -wo[i])[:len(held)]
    r = {"out_of_domain": len(out), "ood_wrong": sum(wrong[i] for i in out), "easy": len(easy), "hard": len(hard),
         "agree": len(hard) - len(dis), "disagree": len(dis), "held_back": len(held), "TP": tp, "FP": len(held) - tp,
         "FN": fn, "TN": len(acc) - fn, "accepted": len(acc),
         "precision_correct": round(100 * (len(acc) - fn) / len(acc), 1) if acc else None,
         "recall_wrong": round(100 * tp / sum(wrong.values()), 1),
         "calls": len(easy) + 5 * len(hard), "word_overlap_TP_same_held": sum(wrong[i] for i in wo_top)}
    assert r["TP"] + r["FP"] + r["FN"] + r["TN"] == len(ids) and r["out_of_domain"] + r["easy"] + r["hard"] == len(ids)
    return r


res = {"n": len(ids), "n_wrong": sum(wrong.values()), "p2_thresholds": {d: round(v, 3) for d, v in p2.items()},
       "median_thresholds": {d: round(v, 3) for d, v in med.items()},
       "margin_quantiles": np.round(np.percentile(list(margin.values()), [1, 5, 25, 50]), 3).tolist(),
       "runs": {f"{a}+{b}": run(a, b) for a in STEP1 for b in STEP2}}
json.dump(res, open(Path(__file__).parent / "thresholds_v2.json", "w"), indent=1)
cols = ["out_of_domain", "ood_wrong", "easy", "hard", "disagree", "held_back", "TP", "FP", "FN", "TN", "precision_correct", "recall_wrong", "calls", "word_overlap_TP_same_held"]
print(pd.DataFrame(res["runs"]).T[cols].to_string())
print("margin pctl 1/5/25/50:", res["margin_quantiles"])
