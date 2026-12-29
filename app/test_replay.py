"""Regression test: the app, run on the 450 evaluation questions with saved data, must reproduce the
post-review evaluation (track2/post_review/thresholds_v2.json, cosine 0.30 + per-token probability 0.5).
Run from the repository root:  python -m app.test_replay
"""
import json
from collections import Counter

from app.framework import ROOT, Framework, ReplayBackend

fw = Framework(ReplayBackend())
pc = {json.loads(l)["question_id"]: json.loads(l) for l in open(ROOT / "track2/outputs/pct_correct.jsonl")}
ds = {q["question_id"]: q["question_text"] for q in json.load(open(ROOT / "data/dataset.json", encoding="utf-8"))}
ids = sorted(i for i, v in pc.items() if v["split"] == "main")
res = {i: fw.ask(ds[i], log=False) for i in ids}
wrong = {i: 1 - pc[i]["sample1_correct"] for i in ids}
held = [i for i in ids if res[i].decision != "accept"]
acc = [i for i in ids if res[i].decision == "accept"]
got = {"out_of_domain": sum(r.decision == "withhold" for r in res.values()),
       "easy": sum(r.difficulty == "easy" for r in res.values()), "hard": sum(r.difficulty == "hard" for r in res.values()),
       "held_back": len(held), "TP": sum(wrong[i] for i in held), "FN": sum(wrong[i] for i in acc),
       "calls": sum(r.model_calls for r in res.values())}
got["FP"], got["TN"] = got["held_back"] - got["TP"], len(acc) - got["FN"]
exp = json.load(open(ROOT / "track2/post_review/thresholds_v2.json"))["runs"]["A0.30+LN2"]
print("decisions:", dict(Counter(r.decision for r in res.values())))
bad = {k: (v, exp[k]) for k, v in got.items() if v != exp[k]}
print("app:", got); print("PASS" if not bad else f"FAIL {bad}")
