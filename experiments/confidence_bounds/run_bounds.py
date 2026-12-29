"""Finite-sample distribution-free confidence bounds for selective LLM answering.

Isolated experiment in experiments/confidence_bounds/ (read-only over data/results/logs).
Zero API calls. Reuses exact post-review label policy: first answer (sample 0) vs GT,
450 questions (347 correct / 103 wrong, base error rate 22.9%).

Computes:
  1. Exact 1-sided Clopper-Pearson bounds (95% confidence) on error rate / accepted accuracy
     for the baseline and framework operating points.
  2. Per-bin 95% Clopper-Pearson confidence intervals on k/5 agreement reliability.
  3. Learn-then-Test (LTT) Fixed Sequence Testing (Angelopoulos et al., 2021) using exact
     1-sided binomial p-values to control selective risk R(lambda) <= alpha with prob >= 1-delta.
     Evaluated across 500 stratified 50/50 cal/test splits (and 1-shot n=450 diagnostic).
  4. Saves bounds_results.json and two PNG plots inside this folder.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, binom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def load_jsonl_by_id(path: Path) -> dict[str, dict]:
    with path.open("r", encoding="utf-8") as f:
        return {r["question_id"]: r for r in (json.loads(line) for line in f if line.strip())}


def nrm(x):
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    s = re.sub(r"[^a-z0-9 ]", " ", str(x).lower())
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def cp_upper(e: int, n: int, delta: float = 0.05) -> float:
    """Exact 1-sided (1-delta) upper confidence bound on true error rate p."""
    if n == 0:
        return 1.0
    if e >= n:
        return 1.0
    return float(beta.ppf(1.0 - delta, e + 1, n - e))


def cp_two_sided(k_ok: int, n: int, delta: float = 0.05) -> tuple[float, float]:
    """Exact 2-sided (1-delta) Clopper-Pearson CI on success probability."""
    if n == 0:
        return (0.0, 1.0)
    lo = 0.0 if k_ok == 0 else float(beta.ppf(delta / 2.0, k_ok, n - k_ok + 1))
    hi = 1.0 if k_ok == n else float(beta.ppf(1.0 - delta / 2.0, k_ok + 1, n - k_ok))
    return (lo, hi)


def ltt_fst(accepted_masks: list[np.ndarray], errors_all: np.ndarray, alpha: float, delta: float = 0.05):
    """Fixed Sequence Testing from strictest mask [0] to loosest mask [-1].

    Returns index of largest sequentially valid threshold (or None if even [0] fails),
    plus its exact p-value.
    """
    best = None
    best_p = None
    for idx, mask in enumerate(accepted_masks):
        n = int(mask.sum())
        if n == 0:
            # No accepted samples cannot certify R <= alpha; continue? No, FST must stop or skip.
            # Stop only when testing fails; skipping empty masks fixed in advance is equivalent.
            continue
        e = int(errors_all[mask].sum())
        p_val = float(binom.cdf(e, n, alpha))
        if p_val <= delta:
            best = idx
            best_p = p_val
        else:
            break
    return best, best_p


def load_dataset():
    pc = {k: v for k, v in load_jsonl_by_id(ROOT / "track2/outputs/pct_correct.jsonl").items() if v["split"] == "main"}
    ids = sorted(pc)
    cor = load_jsonl_by_id(ROOT / "results/correctness.jsonl")
    tf = load_jsonl_by_id(ROOT / "results/ngram_tfidf.jsonl")
    ds = {q["question_id"]: q["category"] for q in json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))}

    # Step 1 (top-5 cosine >= 0.30) and Step 2 (NLL <= ln 2) from saved track2 artifacts
    z_bank = np.load(ROOT / "track2/outputs/bank_emb.npz", allow_pickle=True)
    ref = {d: z_bank["emb"][z_bank["domain"] == d] for d in ("factual", "math", "reasoning")}
    z_q = np.load(ROOT / "track2/outputs/question_emb.npz", allow_pickle=True)
    q_emb = dict(zip(z_q["ids"], z_q["emb"]))
    nll_df = pd.read_csv(ROOT / "track2/outputs/question_nll.csv")
    q_nll = nll_df[nll_df.ref_model == "Qwen/Qwen2.5-1.5B"].set_index("question_id").mean_nll.to_dict()

    ln2 = float(np.log(2.0))
    correct = np.array([int(pc[i]["sample1_correct"]) for i in ids], dtype=int)
    errors = 1 - correct
    cats = np.array([ds[i] for i in ids])

    k_agree = []
    tfidf_u = []
    in_domain = []
    is_easy = []
    for qid in ids:
        arr = [nrm(p["extracted"]) if p["extracted"] not in (None, "") else None for p in cor[qid]["per_sample"]]
        k_agree.append(0 if arr[0] is None else sum(x == arr[0] for x in arr))
        tfidf_u.append(float(tf[qid]["tfidf_uncertainty"]))
        v = q_emb[qid]
        best_cos = max(float(np.sort(ref[d] @ v)[-5:].mean()) for d in ref)
        in_dom = best_cos >= 0.30
        in_domain.append(in_dom)
        is_easy.append(in_dom and (float(q_nll[qid]) <= ln2))

    return {
        "ids": ids,
        "correct": correct,
        "errors": errors,
        "cats": cats,
        "k": np.array(k_agree, dtype=int),
        "tfidf_u": np.array(tfidf_u, dtype=float),
        "in_domain": np.array(in_domain, dtype=bool),
        "is_easy": np.array(is_easy, dtype=bool),
        "is_hard": np.array(in_domain, dtype=bool) & (~np.array(is_easy, dtype=bool)),
    }


def main():
    d = load_dataset()
    N = len(d["ids"])
    err = d["errors"]
    cor = d["correct"]
    k = d["k"]
    tfu = d["tfidf_u"]
    in_dom = d["in_domain"]
    easy = d["is_easy"]
    hard = d["is_hard"]
    calls_fw = np.where(~in_dom, 0, np.where(easy, 1, 5))

    print(f"Loaded N={N}, correct={cor.sum()}, wrong={err.sum()} ({100*err.mean():.1f}% error)")
    print(f"A0.30+LN2 routing: OOD={(~in_dom).sum()}, easy={easy.sum()} (wrong={err[easy].sum()}, acc={100*cor[easy].mean():.1f}%), "
          f"hard={hard.sum()} (wrong={err[hard].sum()}, acc={100*cor[hard].mean():.1f}%), total calls={calls_fw.sum()}")

    # 1. Exact 1-sided 95% Clopper-Pearson bounds for key operating points
    fw_post = easy | (hard & (k == 5))
    fw_thresholds = json.loads((ROOT / "track2/post_review/thresholds_v2.json").read_text(encoding="utf-8"))["runs"]
    # Verify exact match with thresholds_v2.json
    assert int(fw_post.sum()) == fw_thresholds["A0.30+LN2"]["accepted"], (fw_post.sum(), fw_thresholds["A0.30+LN2"]["accepted"])
    assert int(err[fw_post].sum()) == fw_thresholds["A0.30+LN2"]["FN"], (err[fw_post].sum(), fw_thresholds["A0.30+LN2"]["FN"])

    op_points = []
    for name, n_acc, e_acc, calls in [
        ("No check (accept all 450)", 450, int(err.sum()), 450),
        ("Mid-review (P2+MED)", fw_thresholds["P2+MED"]["accepted"], fw_thresholds["P2+MED"]["FN"], fw_thresholds["P2+MED"]["calls"]),
        ("Post-review (A0.30+LN2)", fw_thresholds["A0.30+LN2"]["accepted"], fw_thresholds["A0.30+LN2"]["FN"], fw_thresholds["A0.30+LN2"]["calls"]),
        ("Post-review (A0.30+PPL10)", fw_thresholds["A0.30+PPL10"]["accepted"], fw_thresholds["A0.30+PPL10"]["FN"], fw_thresholds["A0.30+PPL10"]["calls"]),
        ("k=5 on all 450 (2,250 calls)", int((k == 5).sum()), int(err[k == 5].sum()), 2250),
    ]:
        u95 = cp_upper(e_acc, n_acc, 0.05)
        u90 = cp_upper(e_acc, n_acc, 0.10)
        lo95, hi95 = cp_two_sided(n_acc - e_acc, n_acc, 0.05)
        op_points.append({
            "name": name,
            "accepted": n_acc,
            "coverage_pct": round(100 * n_acc / N, 1),
            "errors": e_acc,
            "emp_error_pct": round(100 * e_acc / n_acc, 1),
            "emp_acc_pct": round(100 * (n_acc - e_acc) / n_acc, 1),
            "err_ub95_pct": round(100 * u95, 1),
            "acc_lb95_pct": round(100 * (1 - u95), 1),
            "acc_lb90_pct": round(100 * (1 - u90), 1),
            "acc_ci95_pct": [round(100 * lo95, 1), round(100 * hi95, 1)],
            "calls": calls,
        })

    # 2. Per-bin Clopper-Pearson CIs for k/5 reliability diagram
    bins = []
    for b in range(1, 6):
        m = k == b
        n_b = int(m.sum())
        c_b = int(cor[m].sum())
        lo, hi = cp_two_sided(c_b, n_b, 0.05)
        lb1 = 1.0 - cp_upper(n_b - c_b, n_b, 0.05)
        bins.append({
            "k": b,
            "confidence": b / 5.0,
            "n": n_b,
            "correct": c_b,
            "accuracy": round(c_b / n_b, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "acc_lb95_1sided": round(lb1, 4),
        })

    # 3. Learn-then-Test (LTT) Fixed Sequence Testing across methods
    # Grids fixed strictly BEFORE looking at labels (strictest -> loosest).
    tfidf_grid = [round(x, 2) for x in np.arange(0.05, 1.01, 0.05)]
    k_grid = [5, 4, 3, 2, 1]
    fw_k_grid = [
        ("easy_only", lambda sub: easy[sub]),
        ("easy_or_hard_k5", lambda sub: easy[sub] | (hard[sub] & (k[sub] == 5))),
        ("easy_or_hard_k>=4", lambda sub: easy[sub] | (hard[sub] & (k[sub] >= 4))),
        ("easy_or_hard_k>=3", lambda sub: easy[sub] | (hard[sub] & (k[sub] >= 3))),
        ("easy_or_hard_k>=2", lambda sub: easy[sub] | (hard[sub] & (k[sub] >= 2))),
        ("all_in_domain", lambda sub: in_dom[sub]),
    ]
    fw_tfidf_grid = [("easy_only", -1.0)] + [(f"easy_or_hard_tf<={t:.2f}", t) for t in tfidf_grid]

    def method_masks(name: str, sub_idx: np.ndarray):
        if name == "Word overlap (TF-IDF, 5 calls)":
            labels = [f"tf<={t:.2f}" for t in tfidf_grid]
            masks = [tfu[sub_idx] <= t for t in tfidf_grid]
            call_fn = lambda m: 5 * len(sub_idx)
        elif name == "Agreement k/5 (5 calls)":
            labels = [f"k>={t}" for t in k_grid]
            masks = [k[sub_idx] >= t for t in k_grid]
            call_fn = lambda m: 5 * len(sub_idx)
        elif name == "Framework A0.30+LN2 + k/5 (1,640 calls)":
            labels = [lbl for lbl, _ in fw_k_grid]
            masks = [fn(sub_idx) for _, fn in fw_k_grid]
            call_fn = lambda m: int(calls_fw[sub_idx].sum())
        elif name == "Framework A0.30+LN2 + TF-IDF (1,640 calls)":
            labels = [lbl for lbl, _ in fw_tfidf_grid]
            masks = [easy[sub_idx] | (hard[sub_idx] & (tfu[sub_idx] <= t)) for _, t in fw_tfidf_grid]
            call_fn = lambda m: int(calls_fw[sub_idx].sum())
        else:
            raise ValueError(name)
        return labels, masks, call_fn

    methods = [
        "Word overlap (TF-IDF, 5 calls)",
        "Agreement k/5 (5 calls)",
        "Framework A0.30+LN2 + k/5 (1,640 calls)",
        "Framework A0.30+LN2 + TF-IDF (1,640 calls)",
    ]
    alphas = [0.05, 0.10, 0.15, 0.20]
    delta = 0.05

    # 3a. Single-shot n=450 calibration summary (clearly labeled calibration-only)
    full_idx = np.arange(N)
    full_ltt = {}
    for alpha in alphas:
        full_ltt[str(alpha)] = {}
        for mname in methods:
            labels, masks, call_fn = method_masks(mname, full_idx)
            best, pval = ltt_fst(masks, err[full_idx], alpha, delta)
            if best is None:
                full_ltt[str(alpha)][mname] = {"certified": False, "threshold": None, "coverage_pct": 0.0, "emp_err_pct": None, "calls_per_q": round(call_fn(None) / N, 2)}
            else:
                mk = masks[best]
                full_ltt[str(alpha)][mname] = {
                    "certified": True,
                    "threshold": labels[best],
                    "p_value": round(pval, 5),
                    "accepted": int(mk.sum()),
                    "coverage_pct": round(100 * mk.mean(), 1),
                    "errors": int(err[mk].sum()),
                    "emp_err_pct": round(100 * err[mk].mean(), 1),
                    "err_ub95_pct": round(100 * cp_upper(int(err[mk].sum()), int(mk.sum()), delta), 1),
                    "calls_per_q": round(call_fn(mk) / N, 2),
                }

    # 3b. 500 stratified 50/50 calibration/test splits (proper out-of-sample verification)
    rng = np.random.default_rng(42)
    strata = [np.where((d["cats"] == c) & (err == e))[0] for c in ("factual", "math", "reasoning") for e in (0, 1)]
    n_splits = 500
    cv_ltt = {str(a): {m: {"cert_rate": 0, "test_cov": [], "test_err": [], "test_viol": [], "calls_per_q": []} for m in methods} for a in alphas}

    for _ in range(n_splits):
        cal_parts, tst_parts = [], []
        for s in strata:
            perm = rng.permutation(s)
            half = len(perm) // 2
            cal_parts.append(perm[:half])
            tst_parts.append(perm[half:])
        cal_idx = np.concatenate(cal_parts)
        tst_idx = np.concatenate(tst_parts)

        for alpha in alphas:
            akey = str(alpha)
            for mname in methods:
                _, cal_masks, cal_call_fn = method_masks(mname, cal_idx)
                best, _ = ltt_fst(cal_masks, err[cal_idx], alpha, delta)
                if best is None:
                    continue
                _, tst_masks, tst_call_fn = method_masks(mname, tst_idx)
                tmk = tst_masks[best]
                tn = int(tmk.sum())
                cv_ltt[akey][mname]["cert_rate"] += 1
                cv_ltt[akey][mname]["test_cov"].append(100.0 * tn / len(tst_idx))
                cv_ltt[akey][mname]["calls_per_q"].append(tst_call_fn(tmk) / len(tst_idx))
                if tn > 0:
                    terr = float(err[tst_idx][tmk].mean())
                    cv_ltt[akey][mname]["test_err"].append(100.0 * terr)
                    cv_ltt[akey][mname]["test_viol"].append(int(terr > alpha))

    cv_summary = {}
    for alpha in alphas:
        akey = str(alpha)
        cv_summary[akey] = {}
        for mname in methods:
            st = cv_ltt[akey][mname]
            cr = st["cert_rate"] / n_splits
            if st["cert_rate"] == 0:
                cv_summary[akey][mname] = {"certified_pct": 0.0}
            else:
                cv_summary[akey][mname] = {
                    "certified_pct": round(100 * cr, 1),
                    "mean_test_cov_pct": round(float(np.mean(st["test_cov"])), 1),
                    "mean_test_err_pct": round(float(np.mean(st["test_err"])), 1),
                    "p95_test_err_pct": round(float(np.percentile(st["test_err"], 95)), 1),
                    "emp_test_viol_pct": round(100 * float(np.mean(st["test_viol"])), 1),
                    "mean_calls_per_q": round(float(np.mean(st["calls_per_q"])), 2),
                }

    out = {
        "n": N,
        "n_correct": int(cor.sum()),
        "n_wrong": int(err.sum()),
        "delta": delta,
        "operating_points": op_points,
        "k_agreement_bins_ci": bins,
        "ltt_full_450_cal_only": full_ltt,
        "ltt_500_splits_50_50": cv_summary,
        "note": (
            "LTT Fixed Sequence Testing controls true population risk P(R(lambda_hat) <= alpha) >= 1 - delta "
            "per alpha without Bonferroni penalty under the conditional binomial model. "
            "emp_test_viol_pct measures empirical test-half error > alpha (which also includes finite test-sample noise on n~150-225)."
        ),
    }
    (HERE / "bounds_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    # --- Plot 1: Reliability diagram with exact 95% Clopper-Pearson CIs ---
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5})
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    xs = [b["confidence"] for b in bins]
    ys = [b["accuracy"] for b in bins]
    yerr_lo = [b["accuracy"] - b["ci95"][0] for b in bins]
    yerr_hi = [b["ci95"][1] - b["accuracy"] for b in bins]
    ax.plot([0, 1], [0, 1], color="#888", ls="--", lw=1.2, label="Perfect calibration")
    ax.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], fmt="o-", color="#1f3b73", lw=2, capsize=5,
                markersize=7, label="k/5 agreement (95% Clopper-Pearson CI)")
    for b in bins:
        ax.annotate(f"n={b['n']}", (b["confidence"], b["ci95"][0]),
                    xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.5, color="#333")
    ax.set_xlabel("Confidence = share of 5 answers matching answer 1")
    ax.set_ylabel("Empirical accuracy (first answer)")
    ax.set_xlim(0.08, 1.08)
    ax.set_ylim(-0.04, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="upper left", fontsize=8.8)
    ax.set_title("Reliability Diagram with Exact 95% Confidence Bounds")
    fig.tight_layout()
    fig.savefig(HERE / "reliability_with_ci.png", dpi=160)
    plt.close(fig)

    # --- Plot 2: Risk vs Coverage with 1-sided 95% upper confidence bounds ---
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    # TF-IDF curve
    tf_cov, tf_emp, tf_ub = [], [], []
    for t in tfidf_grid:
        mk = tfu <= t
        n = int(mk.sum())
        if n >= 15:
            e = int(err[mk].sum())
            tf_cov.append(100 * n / N)
            tf_emp.append(100 * e / n)
            tf_ub.append(100 * cp_upper(e, n, 0.05))
    ax.plot(tf_cov, tf_ub, color="#c8553d", lw=2, label="TF-IDF 95% UCB (2,250 calls)")
    ax.plot(tf_cov, tf_emp, color="#c8553d", lw=1.2, ls="--", alpha=0.65, label="TF-IDF empirical error")

    # Adaptive framework + TF-IDF on hard
    fw_cov, fw_emp, fw_ub = [], [], []
    for _, t in fw_tfidf_grid:
        mk = easy | (hard & (tfu <= t))
        n = int(mk.sum())
        e = int(err[mk].sum())
        fw_cov.append(100 * n / N)
        fw_emp.append(100 * e / n)
        fw_ub.append(100 * cp_upper(e, n, 0.05))
    ax.plot(fw_cov, fw_ub, color="#1f3b73", lw=2.2, label="Framework + TF-IDF 95% UCB (1,640 calls)")
    ax.plot(fw_cov, fw_emp, color="#1f3b73", lw=1.2, ls="--", alpha=0.65, label="Framework + TF-IDF empirical error")

    # Highlight fixed post-review operating point
    p_post = next(p for p in op_points if p["name"] == "Post-review (A0.30+LN2)")
    ax.scatter([p_post["coverage_pct"]], [p_post["err_ub95_pct"]], color="black", s=65, zorder=6, marker="D")
    ax.annotate(
        f"Fixed A0.30+LN2\n{p_post['coverage_pct']}% cov, emp {p_post['emp_error_pct']}%\n95% UCB {p_post['err_ub95_pct']}%",
        (p_post["coverage_pct"], p_post["err_ub95_pct"]),
        xytext=(24, -46), textcoords="offset points", fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbb", alpha=0.9),
        arrowprops=dict(arrowstyle="-", color="#333"),
    )

    ax.axhline(10, color="#666", ls=":", lw=1, label="Target risk cap α = 10%")
    ax.axhline(15, color="#999", ls=":", lw=1, label="Target risk cap α = 15%")
    ax.set_xlabel("Coverage (% of 450 questions accepted)")
    ax.set_ylabel("Error rate on accepted answers (%)")
    ax.set_xlim(25, 102)
    ax.set_ylim(0, 30)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8.3, loc="upper left")
    ax.set_title("Selective Risk & Exact 95% Upper Confidence Bounds (n = 450)")
    fig.tight_layout()
    fig.savefig(HERE / "confidence_bounds_curve.png", dpi=160)
    plt.close(fig)

    # Print clean summary tables
    print("\n=== Operating points (exact 1-sided 95% Clopper-Pearson bounds) ===")
    for p in op_points:
        print(f"{p['name']:32s} cov={p['coverage_pct']:5.1f}% ({p['accepted']:3d})  err={p['emp_error_pct']:4.1f}% "
              f"acc={p['emp_acc_pct']:4.1f}%  95% err UCB={p['err_ub95_pct']:4.1f}%  95% acc LCB={p['acc_lb95_pct']:4.1f}%  calls={p['calls']}")

    print("\n=== k/5 agreement reliability (95% Clopper-Pearson CI) ===")
    for b in bins:
        print(f"k={b['k']} (conf {b['confidence']:.1f}) n={b['n']:3d}  acc={100*b['accuracy']:5.1f}%  "
              f"95% CI=[{100*b['ci95'][0]:4.1f}%, {100*b['ci95'][1]:4.1f}%]  1-sided 95% LB={100*b['acc_lb95_1sided']:4.1f}%")

    print("\n=== LTT Fixed Sequence Testing (full n=450, calibration-only, delta=0.05) ===")
    for alpha in alphas:
        print(f"  alpha={100*alpha:.0f}%:")
        for mname in methods:
            r = full_ltt[str(alpha)][mname]
            if r["certified"]:
                print(f"    {mname:42s} thr={r['threshold']:22s} cov={r['coverage_pct']:5.1f}% err={r['emp_err_pct']:4.1f}% p={r['p_value']:.4f} calls/Q={r['calls_per_q']}")
            else:
                print(f"    {mname:42s} NOT certified at delta=0.05")

    print("\n=== LTT 500 stratified 50/50 splits (cal=225 -> test=225, delta=0.05) ===")
    for alpha in alphas:
        print(f"  alpha={100*alpha:.0f}%:")
        for mname in methods:
            r = cv_summary[str(alpha)][mname]
            if r["certified_pct"] == 0:
                print(f"    {mname:42s} certified=0.0%")
            else:
                print(f"    {mname:42s} cert={r['certified_pct']:5.1f}%  test_cov={r['mean_test_cov_pct']:5.1f}%  "
                      f"test_err={r['mean_test_err_pct']:4.1f}% (p95={r['p95_test_err_pct']:4.1f}%)  viol={r['emp_test_viol_pct']:4.1f}%  calls/Q={r['mean_calls_per_q']}")


if __name__ == "__main__":
    main()
