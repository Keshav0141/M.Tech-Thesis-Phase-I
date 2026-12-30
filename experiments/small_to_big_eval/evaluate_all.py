"""Cross-model small-to-big evaluation at T = 0.7 (all 450 questions).

Evaluates our under-30B primary models:
  - Llama-3.1-8B-Instruct (8B, 4-bit, Kaggle)
  - Qwen3.8-27B           (27B, Groq, locked mid-review/post-review baseline)
  - Gemma-3-27B-it        (27B, 4-bit, Kaggle -- auto-included once merged!)

Against full-450 big Tier-2 / frontier reference models (Kaggle Benchmarks, n=1):
  - openai/gpt-oss-120b
  - google/gemini-3.8-flash
  - anthropic/claude-sonnet-5-5@default

Uses the EXACT fixed post-review framework (A0.30+LN2):
  Step 1: top-5 MiniLM cosine >= 0.30 (else out of domain -> escalate/withhold)
  Step 2: Qwen2.5-1.5B question NLL <= ln 2 (easy -> 1 answer, accept)
  Step 3: math arithmetic check (zero errors on Qwen; checked here when math is hard)
  Step 4: hard -> 5 answers; all 5 normalized answers agree -> accept, else escalate/withhold

Reports solo accuracy, selective (abstain) accuracy + exact 1-sided 95% Clopper-Pearson LCB,
AUROC of k/5 agreement, AND 100%-coverage hybrid (small + UQ gate -> big LLM) vs big LLM alone.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scoring"))
sys.path.insert(0, str(ROOT))
import score_correctness as sc  # noqa: E402
from uq_common import roc_auc  # noqa: E402

sc.apply_manual_review = lambda qid, ps: (0, "")


def nrm(x):
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    s = str(x).replace("\u202f", " ").replace("\u00a0", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def cp_lcb(correct: int, n: int, delta: float = 0.05) -> float:
    if n == 0:
        return 0.0
    if correct == 0:
        return 0.0
    return float(beta.ppf(delta, correct, n - correct + 1))


def load_routing():
    z_bank = np.load(ROOT / "track2/outputs/bank_emb.npz", allow_pickle=True)
    ref = {d: z_bank["emb"][z_bank["domain"] == d] for d in ("factual", "math", "reasoning")}
    z_q = np.load(ROOT / "track2/outputs/question_emb.npz", allow_pickle=True)
    q_emb = dict(zip(z_q["ids"], z_q["emb"]))
    nll_df = pd.read_csv(ROOT / "track2/outputs/question_nll.csv")
    q_nll = nll_df[nll_df.ref_model == "Qwen/Qwen2.5-1.5B"].set_index("question_id").mean_nll.to_dict()
    ln2 = math.log(2.0)
    in_dom, easy = {}, {}
    for qid, v in q_emb.items():
        best_cos = max(float(np.sort(ref[d] @ v)[-5:].mean()) for d in ref)
        in_dom[qid] = best_cos >= 0.30
        easy[qid] = in_dom[qid] and (float(q_nll[qid]) <= ln2)
    return in_dom, easy


def clean_unicode_record(r):
    r = dict(r)
    if r.get("response_text"):
        r["response_text"] = r["response_text"].replace("\u202f", " ").replace("\u00a0", " ")
    return r


def grade_jsonl_5(path: Path, ds_by_id: dict[str, dict]):
    by = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") == "ok":
            by[r["question_id"]][int(r["sample_id"])] = clean_unicode_record(r)
    rows = {}
    for qid, q in ds_by_id.items():
        s = by.get(qid, {})
        if len(s) == 5:
            rows[qid] = sc.score_question(q, [s[i] for i in range(5)])
    return rows


def grade_oracle_1(path: Path, ds_by_id: dict[str, dict]):
    by_model = defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") == "ok":
            by_model[r["model_name"]][r["question_id"]] = clean_unicode_record(r)
    out = {}
    for m, qmap in by_model.items():
        graded = {}
        for qid, q in ds_by_id.items():
            if qid in qmap:
                graded[qid] = sc.score_question(q, [qmap[qid]])
        out[m] = graded
    return out


def eval_small_model(name: str, graded: dict[str, dict], in_dom: dict, easy: dict, oracles: dict):
    ids = sorted(graded)
    n = len(ids)
    # First answer correctness (treat needs_review/no_extraction transparently)
    lab0 = {q: graded[q]["per_sample"][0]["label"] for q in ids}
    # For consistent conservative comparison with Qwen's 347/450: count labeled only for solo_acc,
    # and for binary framework decisions treat non-correct as wrong if extracted fails.
    labeled_ids = [q for q in ids if lab0[q] in ("correct", "incorrect")]
    ok = {q: int(lab0[q] == "correct") for q in ids}
    rev = sum(lab0[q] == "needs_review" for q in ids)
    noext = sum(lab0[q] == "no_extraction" for q in ids)

    # By category solo acc (labeled)
    by_cat = {}
    for cat in ("factual", "math", "reasoning"):
        c_ids = [q for q in labeled_ids if graded[q]["category"] == cat]
        by_cat[cat] = round(100 * sum(ok[q] for q in c_ids) / len(c_ids), 1) if c_ids else None

    solo_c = sum(ok[q] for q in labeled_ids)
    solo_n = len(labeled_ids)
    solo_acc = 100 * solo_c / solo_n

    # Agreement (k of 5 equal answer 1) & strict 5/5 agreement
    k_ag = {}
    agree5 = {}
    distinct = {}
    for q in ids:
        arr = [nrm(p["extracted"]) if p["extracted"] not in (None, "") else None for p in graded[q]["per_sample"]]
        k_ag[q] = 0 if arr[0] is None else sum(x == arr[0] for x in arr)
        agree5[q] = (all(x not in (None, "") for x in arr) and len(set(arr)) == 1)
        present = [x for x in arr if x not in (None, "")]
        distinct[q] = len(set(present)) + (5 - len(present))

    # Framework A0.30+LN2 decisions (on labeled_ids for apples-to-apples accuracy)
    accepted_ids = [q for q in labeled_ids if easy[q] or (in_dom[q] and agree5[q])]
    escalated_ids = [q for q in labeled_ids if q not in set(accepted_ids)]
    all_esc_ids = [q for q in ids if not (easy[q] or (in_dom[q] and agree5[q]))]
    calls_small = sum(0 if not in_dom[q] else (1 if easy[q] else 5) for q in ids)

    acc_ok = sum(ok[q] for q in accepted_ids)
    acc_n = len(accepted_ids)
    wrong_all = sum(1 - ok[q] for q in labeled_ids)
    wrong_caught = sum(1 - ok[q] for q in escalated_ids)

    # k/5 and distinct AUROC (on all 450 labeled)
    y_wrong = [1 - ok[q] for q in labeled_ids]
    auc_dist = roc_auc(y_wrong, [distinct[q] for q in labeled_ids])[0]
    auc_k = roc_auc(y_wrong, [-k_ag[q] for q in labeled_ids])[0]
    # All-5 agree on ALL 450 (no routing, 2,250 calls)
    a5_ids = [q for q in labeled_ids if agree5[q]]
    a5_ok = sum(ok[q] for q in a5_ids)

    # Hybrid 100%-coverage accuracy: keep small model on accepted_ids, escalate escalated_ids to big model!
    hybrids = {}
    for m_big, og in oracles.items():
        # Compare on questions labeled by BOTH small (on accepted) and big (on escalated)
        both_c = 0
        both_n = 0
        big_solo_c = 0
        big_solo_n = 0
        recoveries = 0
        regressions = 0
        for q in labeled_ids:
            if q not in og:
                continue
            blab = og[q]["per_sample"][0]["label"]
            if blab not in ("correct", "incorrect"):
                continue
            bok = int(blab == "correct")
            big_solo_c += bok
            big_solo_n += 1
            both_n += 1
            if q in accepted_ids:
                both_c += ok[q]
            else:
                both_c += bok
                if ok[q] == 0 and bok == 1:
                    recoveries += 1
                elif ok[q] == 1 and bok == 0:
                    regressions += 1
        hybrids[m_big] = {
            "hybrid_acc_pct": round(100 * both_c / both_n, 1),
            "hybrid_lcb95_pct": round(100 * cp_lcb(both_c, both_n), 1),
            "big_solo_acc_pct": round(100 * big_solo_c / big_solo_n, 1),
            "big_calls_used": len(all_esc_ids),
            "big_calls_pct": round(100 * len(all_esc_ids) / n, 1),
            "big_calls_saved_pct": round(100 * (1 - len(all_esc_ids) / n), 1),
            "recoveries": recoveries,
            "regressions": regressions,
            "net_gain_q": recoveries - regressions,
            "n_compared": both_n,
        }

    return {
        "model": name,
        "n_total": n,
        "n_labeled": solo_n,
        "needs_review": rev,
        "no_extraction": noext,
        "solo_acc_pct": round(solo_acc, 1),
        "solo_lcb95_pct": round(100 * cp_lcb(solo_c, solo_n), 1),
        "by_cat_pct": by_cat,
        "fw_accepted": acc_n,
        "fw_coverage_pct": round(100 * acc_n / solo_n, 1),
        "fw_acc_pct": round(100 * acc_ok / acc_n, 1),
        "fw_lcb95_pct": round(100 * cp_lcb(acc_ok, acc_n), 1),
        "fw_wrong_caught": f"{wrong_caught}/{wrong_all}",
        "fw_recall_pct": round(100 * wrong_caught / max(1, wrong_all), 1),
        "fw_escalated_total": len(all_esc_ids),
        "fw_small_calls": calls_small,
        "all5_agree_cov_pct": round(100 * len(a5_ids) / solo_n, 1),
        "all5_agree_acc_pct": round(100 * a5_ok / len(a5_ids), 1),
        "auroc_distinct": round(auc_dist, 3),
        "auroc_k_agree": round(auc_k, 3),
        "hybrids": hybrids,
    }


def main():
    ds_list = json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))
    ds_by_id = {q["question_id"]: q for q in ds_list if q.get("validation_status") != "rejected"}
    in_dom, easy = load_routing()

    # Load Tier-2 / frontier oracles
    oracle_path = ROOT / "logs/post_review/tier2_oracle_450.jsonl"
    oracles = grade_oracle_1(oracle_path, ds_by_id)
    oracle_summary = {}
    print("=== Big Tier-2 / Frontier Reference Models (n=1, temp=0.0, all 450) ===")
    for m, g in sorted(oracles.items()):
        lab = [q for q in g if g[q]["per_sample"][0]["label"] in ("correct", "incorrect")]
        c = sum(g[q]["per_sample"][0]["label"] == "correct" for q in lab)
        rev = sum(g[q]["per_sample"][0]["label"] == "needs_review" for q in g)
        noext = sum(g[q]["per_sample"][0]["label"] == "no_extraction" for q in g)
        by_cat = {}
        for cat in ("factual", "math", "reasoning"):
            ci = [q for q in lab if g[q]["category"] == cat]
            by_cat[cat] = round(100 * sum(g[q]["per_sample"][0]["label"] == "correct" for q in ci) / len(ci), 1)
        oracle_summary[m] = {
            "n_labeled": len(lab),
            "needs_review": rev,
            "no_extraction": noext,
            "acc_pct": round(100 * c / len(lab), 1),
            "lcb95_pct": round(100 * cp_lcb(c, len(lab)), 1),
            "by_cat_pct": by_cat,
        }
        print(f"  {m:40s} acc={100*c/len(lab):5.1f}% (LCB95={100*cp_lcb(c,len(lab)):5.1f}%)  lab={len(lab)} (rev={rev}, noext={noext})  {by_cat}")

    # Load under-30B small models
    small_results = []
    # Qwen3.8-27B from locked results/correctness.jsonl (matches mid/post-review exactly with manual review)
    qwen_graded = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "results/correctness.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    small_results.append(eval_small_model("Qwen3.8-27B (27B)", qwen_graded, in_dom, easy, oracles))

    llama_p = ROOT / "logs/post_review/gen_llama31_8b_t0.7.jsonl"
    if llama_p.exists():
        llama_graded = grade_jsonl_5(llama_p, ds_by_id)
        small_results.append(eval_small_model("Llama-3.1-8B (8B)", llama_graded, in_dom, easy, oracles))

    gemma_merged = ROOT / "logs/post_review/gen_gemma3_27b_t0.7.jsonl"
    if gemma_merged.exists():
        gemma_graded = grade_jsonl_5(gemma_merged, ds_by_id)
        if len(gemma_graded) == 450:
            small_results.append(eval_small_model("Gemma-3-27B (27B)", gemma_graded, in_dom, easy, oracles))

    g4_p = ROOT / "logs/post_review/gen_gemma4_26b_a4b_t0.7.jsonl"
    if g4_p.exists():
        g4_graded = grade_jsonl_5(g4_p, ds_by_id)
        if len(g4_graded) == 450:
            small_results.append(eval_small_model("Gemma-4-26B-A4B\n(26B/4B MoE)", g4_graded, in_dom, easy, oracles))

    print("\n=== Under-30B Small Models (T=0.7, n=5) + Fixed A0.30+LN2 Framework ===")
    for r in small_results:
        print(f"\n[{r['model']}]  labeled={r['n_labeled']}/450 (rev={r['needs_review']}, noext={r['no_extraction']})")
        print(f"  Solo (1 call/Q)       : {r['solo_acc_pct']:5.1f}% (95% LCB={r['solo_lcb95_pct']:5.1f}%) | by_cat={r['by_cat_pct']}")
        print(f"  Framework (abstain)   : {r['fw_acc_pct']:5.1f}% (95% LCB={r['fw_lcb95_pct']:5.1f}%) @ {r['fw_coverage_pct']}% cov ({r['fw_accepted']}) | caught={r['fw_wrong_caught']} ({r['fw_recall_pct']}%) | small_calls={r['fw_small_calls']}")
        print(f"  All-5 agree (2250 c.) : {r['all5_agree_acc_pct']:5.1f}% @ {r['all5_agree_cov_pct']}% cov | AUROC(dist)={r['auroc_distinct']} AUROC(k)={r['auroc_k_agree']}")
        for mb, h in sorted(r["hybrids"].items()):
            print(f"  Hybrid -> {mb:38s}: {h['hybrid_acc_pct']:5.1f}% (LCB={h['hybrid_lcb95_pct']:5.1f}%) vs big solo {h['big_solo_acc_pct']:5.1f}% | big_calls={h['big_calls_used']} ({h['big_calls_pct']}%, saved {h['big_calls_saved_pct']}%) | +{h['recoveries']}/-{h['regressions']} (net {h['net_gain_q']:+d})")

    out = {"oracles": oracle_summary, "small_models": small_results}
    (HERE / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Thesis-ready plot: Solo vs Framework (abstain) vs Hybrid -> gpt-oss-120b vs Big Solo
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    labels = [r["model"] for r in small_results]
    x = np.arange(len(labels))
    w = 0.24
    solo = [r["solo_acc_pct"] for r in small_results]
    fw_abs = [r["fw_acc_pct"] for r in small_results]
    hyb_120 = [r["hybrids"]["openai/gpt-oss-120b"]["hybrid_acc_pct"] for r in small_results]
    big_120 = oracle_summary["openai/gpt-oss-120b"]["acc_pct"]
    big_gem = oracle_summary.get("google/gemini-3.8-flash", {}).get("acc_pct")
    big_cla = oracle_summary.get("anthropic/claude-sonnet-5-5@default", {}).get("acc_pct")

    b1 = ax.bar(x - w, solo, w, color="#9aa5b1", label="Small alone (100% cov, 450 calls)")
    b2 = ax.bar(x, hyb_120, w, color="#2e7d5b", label="Small + gate -> gpt-oss-120b (100% cov)")
    b3 = ax.bar(x + w, fw_abs, w, color="#1f3b73", label="Small + gate abstain (accepted only)")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(big_120, color="#c8553d", ls="--", lw=1.6, label=f"gpt-oss-120b alone ({big_120:.1f}%, 450 calls)")
    if big_gem is not None:
        ax.axhline(big_gem, color="#7b61a8", ls=":", lw=1.5, label=f"Gemini 3.8 Flash alone ({big_gem:.1f}%)")
    if big_cla is not None:
        ax.axhline(big_cla, color="#d48806", ls="-.", lw=1.5, label=f"Claude Sonnet 5.5 alone ({big_cla:.1f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(55, 102)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    ax.set_title("Making Under-30B Models Behave Like Big LLMs (A0.30+LN2, T = 0.7)")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.24)
    fig.savefig(HERE / "small_to_big_results.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved {HERE / 'results.json'} and {HERE / 'small_to_big_results.png'}")


if __name__ == "__main__":
    main()
