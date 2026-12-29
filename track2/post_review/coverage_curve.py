"""Coverage vs accuracy (selective prediction) and calibration, saved data only, 450 questions, temperature 0.7.

Label: first answer correct vs ground truth. Answer the most confident questions first; coverage = share answered.
Scores: agreement with first answer (k of 5 answers equal answer 1), word overlap, Semantic Entropy, NumSets.
Framework points: mid-review rules and post-review fixed rules (cosine 0.30 + per-token prob 0.5).
Calibration: confidence = k/5, ECE over the 5 bins k = 1..5.
Output: track2/post_review/coverage_curve.json, coverage_curve.png, reliability.png
"""
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]; HERE = Path(__file__).parent
L = lambda f: {json.loads(l)["question_id"]: json.loads(l) for l in open(f)}
pc = {k: v for k, v in L(ROOT / "track2/outputs/pct_correct.jsonl").items() if v["split"] == "main"}
ids = sorted(pc); N = len(ids)
correct = np.array([pc[i]["sample1_correct"] for i in ids], dtype=float)
cor = L(ROOT / "results/correctness.jsonl")


def nrm(x):
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    s = re.sub(r"[^a-z0-9 ]", " ", str(x).lower()); s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def k_agree(i):
    a = [nrm(p["extracted"]) if p["extracted"] not in (None, "") else None for p in cor[i]["per_sample"]]
    return 0 if a[0] is None else sum(x == a[0] for x in a)


k = np.array([k_agree(i) for i in ids])
tf, se, gm = L(ROOT / "results/ngram_tfidf.jsonl"), L(ROOT / "results/semantic_entropy.jsonl"), L(ROOT / "results/graph_methods.jsonl")
CONF = {"Agreement with answer 1 (k of 5)": k.astype(float),
        "Word overlap (TF-IDF)": -np.array([tf[i]["tfidf_uncertainty"] for i in ids]),
        "Semantic Entropy": -np.array([se[i]["semantic_entropy"] for i in ids]),
        "NumSets": -np.array([gm[i]["num_sets"] for i in ids], dtype=float)}


def curve(conf):
    """Accuracy of the answered set at each coverage; ties are broken by averaging over random orders."""
    rng = np.random.default_rng(0); acc = np.zeros(N)
    for _ in range(200):
        o = np.lexsort((rng.random(N), -conf)); acc += np.cumsum(correct[o]) / np.arange(1, N + 1)
    return acc / 200


cov = np.arange(1, N + 1) / N
res = {"n": N, "n_correct": int(correct.sum()), "base_accuracy": round(100 * correct.mean(), 1), "methods": {}}
for m, c in CONF.items():
    a = curve(c)
    res["methods"][m] = {"aurc_error": round(float(np.mean(1 - a)), 4),
                         "accuracy_at": {f"{p}%": round(100 * float(a[int(round(p / 100 * N)) - 1]), 1) for p in (50, 70, 80, 90, 100)}}
oracle = np.sort(correct)[::-1]; a_or = np.cumsum(oracle) / np.arange(1, N + 1)
res["oracle_aurc_error"] = round(float(np.mean(1 - a_or)), 4)
res["random_aurc_error"] = round(float(1 - correct.mean()), 4)
fw = json.load(open(HERE / "thresholds_v2.json"))["runs"]
PTS = {"Framework, mid-review rules": fw["P2+MED"], "Framework, fixed rules (post-review)": fw["A0.30+LN2"]}
res["framework_points"] = {n: {"answered": r["accepted"], "coverage": round(100 * r["accepted"] / N, 1), "accuracy": r["precision_correct"], "calls": r["calls"]} for n, r in PTS.items()}

# calibration of k/5
bins = []
for b in range(0, 6):
    m = k == b
    if m.sum():
        bins.append({"k": b, "confidence": b / 5, "n": int(m.sum()), "accuracy": round(float(correct[m].mean()), 3)})
res["calibration_bins"] = bins
res["ece"] = round(sum(x["n"] / N * abs(x["accuracy"] - x["confidence"]) for x in bins), 4)
json.dump(res, open(HERE / "coverage_curve.json", "w"), indent=1)

# plots
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
fig, ax = plt.subplots(figsize=(8, 5.2))
cols = ["#1f3b73", "#c8553d", "#5b8e7d", "#8a6fb3"]
for (m, c), col in zip(CONF.items(), cols):
    ax.plot(100 * cov, 100 * curve(c), color=col, lw=2, label=m)
ax.plot(100 * cov, 100 * a_or, color="#999", ls=":", lw=1.5, label="Best possible (oracle)")
ax.axhline(100 * correct.mean(), color="#999", ls="--", lw=1, label=f"Answer everything ({100 * correct.mean():.1f}%)")
for (n, p), mk in zip(res["framework_points"].items(), ["s", "D"]):
    ax.scatter(p["coverage"], p["accuracy"], marker=mk, s=70, color="black", zorder=5)
    ax.annotate(f"{n}\n{p['answered']} answered, {p['accuracy']}%", (p["coverage"], p["accuracy"]), xytext=(-150, -40 if mk == "s" else 18),
                textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="-", color="#555"))
ax.set_xlabel("Coverage: % of questions answered (most confident first)"); ax.set_ylabel("Accuracy of answered questions (%)")
ax.set_xlim(0, 100); ax.set_ylim(60, 101); ax.grid(alpha=0.25); ax.legend(fontsize=8.5, loc="lower left", frameon=False)
ax.set_title("Coverage vs accuracy, 450 questions (first answer judged)")
fig.tight_layout(); fig.savefig(HERE / "coverage_curve.png", dpi=160)

fig, ax = plt.subplots(figsize=(5.2, 5))
ax.plot([0, 1], [0, 1], color="#999", ls="--", lw=1, label="Perfect calibration")
ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], marker="o", color="#1f3b73", lw=2, label=f"k/5 (ECE {res['ece']:.3f})")
for b in bins:
    ax.annotate(f"n={b['n']}", (b["confidence"], b["accuracy"]), xytext=(6, -12), textcoords="offset points", fontsize=8.5)
ax.set_xlabel("Confidence = share of 5 answers equal to answer 1"); ax.set_ylabel("Share of first answers correct")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=9)
ax.set_title("Reliability diagram"); fig.tight_layout(); fig.savefig(HERE / "reliability.png", dpi=160)
print(json.dumps({k_: v for k_, v in res.items() if k_ != "calibration_bins"}, indent=1)); print(bins)
