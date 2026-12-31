"""Free-hosted-API-only thesis summary (zero paid APIs, zero local GPU required).

Strictly includes ONLY models currently verified available on free external APIs:
  Small/mid primary models:
    - Qwen3.8-27B          (Groq free tier)
    - Gemma-4-26B-A4B MoE  (Google AI Studio + OpenRouter :free)
    - Gemma-4-31B          (Google AI Studio + OpenRouter :free)
  Big Tier-2 escalation models:
    - openai/gpt-oss-120b  (Groq free tier)
    - gemini-3.8-flash     (Google AI Studio free tier)

Reads existing logs & cached results (read-only, zero API calls).
Outputs:
  - experiments/free_api_only_report/free_api_summary.json
  - experiments/free_api_only_report/free_api_summary.png
  - experiments/free_api_only_report/README.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/small_to_big_eval"))
import evaluate_all as ev  # noqa: E402


def compute_early_exit(graded: dict[str, dict]) -> list[dict]:
    ids = sorted(graded)
    lab0 = {q: graded[q]["per_sample"][0]["label"] for q in ids}
    labeled = [q for q in ids if lab0[q] in ("correct", "incorrect")]
    ok = {q: int(lab0[q] == "correct") for q in labeled}
    ans = {
        q: [ev.nrm(p["extracted"]) if p["extracted"] not in (None, "") else None for p in graded[q]["per_sample"]]
        for q in ids
    }

    def summarise(rule: str, acc_ids: list[str], total_calls: int):
        n = len(acc_ids)
        c = sum(ok[q] for q in acc_ids)
        wrong_all = sum(1 - ok[q] for q in labeled)
        caught = wrong_all - (n - c)
        return {
            "rule": rule,
            "calls": total_calls,
            "calls_per_q": round(total_calls / len(ids), 2),
            "coverage_pct": round(100 * n / len(labeled), 1),
            "accuracy_pct": round(100 * c / n, 1),
            "lcb95_pct": round(100 * ev.cp_lcb(c, n), 1),
            "caught": caught,
            "wrong_all": wrong_all,
            "recall_pct": round(100 * caught / max(1, wrong_all), 1),
            "needs_local_models": False,
        }

    def eq(q, k):
        a = ans[q][:k]
        return all(x not in (None, "") for x in a) and len(set(a)) == 1

    # 1. Ask 2 (2/2)
    acc2 = [q for q in labeled if eq(q, 2)]
    # 2. Early-stop 2->3 (if first 2 disagree, stop at 2; else ask 3rd to confirm 3/3)
    calls_23 = sum(3 if eq(q, 2) else 2 for q in ids)
    acc23 = [q for q in labeled if eq(q, 3)]
    # 3. Early-stop 5/5 seq (stop at 2 if disagree -> 2 calls; only ask up to 5 while agreeing)
    calls_5seq = 0
    for q in ids:
        c = 2
        if eq(q, 2):
            c = 3
            if eq(q, 3):
                c = 4
                if eq(q, 4):
                    c = 5
        calls_5seq += c
    acc5 = [q for q in labeled if eq(q, 5)]
    return [
        summarise("Ask 2 (2/2 agree)", acc2, 2 * len(ids)),
        summarise("Early-stop 2->3 (3/3)", acc23, calls_23),
        summarise("Early-stop 5/5 seq.", acc5, calls_5seq),
    ]


def main():
    ds_list = json.loads((ROOT / "data/dataset.json").read_text(encoding="utf-8"))
    ds_by_id = {q["question_id"]: q for q in ds_list if q.get("validation_status") != "rejected"}
    in_dom, easy = ev.load_routing()
    all_oracles = ev.grade_oracle_1(ROOT / "logs/post_review/tier2_oracle_450.jsonl", ds_by_id)
    overrides = json.loads((HERE / "manual_overrides.json").read_text(encoding="utf-8"))

    def apply_overrides(model_key: str, graded: dict[str, dict]):
        ov = overrides.get(model_key, {})
        for qid, lbl in ov.items():
            if qid in graded:
                graded[qid]["per_sample"][0]["label"] = lbl
                graded[qid]["per_sample"][0]["label_source"] = "manual_override"

    FREE_BIG = {
        "openai/gpt-oss-120b": ("gpt-oss-120b (117B)", "Groq free tier"),
        "google/gemini-3.8-flash": ("Gemini 3.8 Flash", "Google AI Studio free tier"),
    }
    oracles = {k: all_oracles[k] for k in FREE_BIG}
    for k in oracles:
        apply_overrides(k, oracles[k])

    big_out = {}
    for m, (lbl, api) in FREE_BIG.items():
        g = oracles[m]
        lab = [q for q in g if g[q]["per_sample"][0]["label"] in ("correct", "incorrect")]
        c = sum(g[q]["per_sample"][0]["label"] == "correct" for q in lab)
        by_cat = {
            cat: round(100 * sum(g[q]["per_sample"][0]["label"] == "correct" for q in lab if g[q]["category"] == cat) / sum(g[q]["category"] == cat for q in lab), 1)
            for cat in ("factual", "math", "reasoning")
        }
        big_out[m] = {
            "label": lbl,
            "api": api,
            "n_labeled": len(lab),
            "acc_pct": round(100 * c / len(lab), 1),
            "lcb95_pct": round(100 * ev.cp_lcb(c, len(lab)), 1),
            "by_cat_pct": by_cat,
        }

    qwen_graded = {json.loads(l)["question_id"]: json.loads(l) for l in (ROOT / "results/correctness.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    g4_moe_graded = ev.grade_jsonl_5(ROOT / "logs/post_review/gen_gemma4_26b_a4b_t0.7.jsonl", ds_by_id)
    g4_31b_graded = ev.grade_jsonl_5(ROOT / "logs/post_review/gen_gemma4_31b_t0.7.jsonl", ds_by_id)
    apply_overrides("Gemma-4-26B-A4B", g4_moe_graded)
    apply_overrides("Gemma-4-31B", g4_31b_graded)

    specs = [
        ("Qwen3.8-27B", "Groq free tier", qwen_graded),
        ("Gemma-4-26B-A4B", "Google AI Studio + OpenRouter :free", g4_moe_graded),
        ("Gemma-4-31B", "Google AI Studio + OpenRouter :free", g4_31b_graded),
    ]

    models_out = []
    for name, api_src, graded in specs:
        r = ev.eval_small_model(name, graded, in_dom, easy, oracles)
        hyb = {
            mb: {"label": FREE_BIG[mb][0], "api": FREE_BIG[mb][1], **r["hybrids"][mb]}
            for mb in FREE_BIG
        }
        models_out.append({
            "model": name,
            "free_api": api_src,
            "n_labeled": r["n_labeled"],
            "needs_review": r["needs_review"],
            "no_extraction": r["no_extraction"],
            "solo_acc_pct": r["solo_acc_pct"],
            "solo_lcb95_pct": r["solo_lcb95_pct"],
            "by_cat_pct": r["by_cat_pct"],
            "fw_a030_ln2": {
                "calls_per_q": round(r["fw_small_calls"] / r["n_total"], 2),
                "coverage_pct": r["fw_coverage_pct"],
                "acc_pct": r["fw_acc_pct"],
                "lcb95_pct": r["fw_lcb95_pct"],
                "wrong_caught": r["fw_wrong_caught"],
                "recall_pct": r["fw_recall_pct"],
                "needs_local_models": True,
            },
            "zero_local_early_exit": compute_early_exit(graded),
            "auroc_k_agree": r["auroc_k_agree"],
            "hybrids": hyb,
        })

    summary = {
        "policy": "Strictly free hosted APIs only (zero paid APIs, zero laptop GPU required for inference).",
        "primary_models": models_out,
        "tier2_big_models": big_out,
    }
    (HERE / "free_api_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Side-by-side plot
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0))

    ax = axes[0]
    labels = [m["model"] for m in models_out]
    x = np.arange(len(labels))
    w = 0.20
    solo = [m["solo_acc_pct"] for m in models_out]
    hyb_120 = [m["hybrids"]["openai/gpt-oss-120b"]["hybrid_acc_pct"] for m in models_out]
    hyb_gem = [m["hybrids"]["google/gemini-3.8-flash"]["hybrid_acc_pct"] for m in models_out]
    abstain = [m["fw_a030_ln2"]["acc_pct"] for m in models_out]

    b1 = ax.bar(x - 1.5 * w, solo, w, color="#9aa5b1", label="Primary solo (450 calls)")
    b2 = ax.bar(x - 0.5 * w, hyb_120, w, color="#2e7d5b", label="-> gpt-oss-120b (100% cov)")
    b3 = ax.bar(x + 0.5 * w, hyb_gem, w, color="#7b61a8", label="-> Gemini 3.8 Flash (100% cov)")
    b4 = ax.bar(x + 1.5 * w, abstain, w, color="#1f3b73", label="Abstain (A0.30+LN2)")
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.3, fontweight="bold")
    ax.axhline(big_out["openai/gpt-oss-120b"]["acc_pct"], color="#c8553d", ls="--", lw=1.4, label=f"gpt-oss-120b solo ({big_out['openai/gpt-oss-120b']['acc_pct']:.1f}%)")
    ax.axhline(big_out["google/gemini-3.8-flash"]["acc_pct"], color="#444", ls=":", lw=1.4, label=f"Gemini 3.8 Flash solo ({big_out['google/gemini-3.8-flash']['acc_pct']:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(70, 100)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Free-API Small-to-Big Results (T = 0.7)")

    ax = axes[1]
    colors = {"Qwen3.8-27B": "#1f3b73", "Gemma-4-26B-A4B": "#2e7d5b", "Gemma-4-31B": "#c8553d"}
    for m in models_out:
        pts = [(1.0, m["solo_acc_pct"], "1")]
        for row in m["zero_local_early_exit"]:
            tag = "2/2" if "Ask 2" in row["rule"] else ("2->3" if "2->3" in row["rule"] else "5/5*")
            pts.append((row["calls_per_q"], row["accuracy_pct"], tag))
        pts.sort(key=lambda t: t[0])
        c = colors[m["model"]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, lw=2.2, markersize=6.5, label=f"{m['model']} (no local models!)")
        for cx, cy, tag in pts:
            ax.annotate(tag, (cx, cy), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.6, color=c)
    ax.axhline(big_out["google/gemini-3.8-flash"]["acc_pct"], color="#444", ls=":", lw=1.4, label=f"Gemini 3.8 Flash solo ({big_out['google/gemini-3.8-flash']['acc_pct']:.1f}%)")
    ax.axhline(big_out["openai/gpt-oss-120b"]["acc_pct"], color="#888", ls="--", lw=1.3, label=f"gpt-oss-120b solo ({big_out['openai/gpt-oss-120b']['acc_pct']:.1f}%)")
    ax.set_xlabel("Avg. free API calls per question (lower = cheaper)")
    ax.set_ylabel("Accepted accuracy (%)")
    ax.set_xlim(0.7, 5.1)
    ax.set_ylim(75, 97)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    ax.set_title("Zero-Local-Model Early-Exit (Pure Web UI Ready)")

    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    fig.savefig(HERE / "free_api_summary.png", dpi=160)
    plt.close(fig)

    md_lines = [
        "# Free-Hosted-API-Only Thesis Results",
        "",
        "Strictly includes **only models available on free external APIs** (no paid-only APIs, no laptop GPU needed for inference).",
        "",
        "## Verified Free API Stack",
        "",
        "| Model | Role | Free API Provider(s) |",
        "|---|---|---|",
        "| `qwen/qwen3.8-27b` | Primary (`27B` dense) | Groq free tier (`100 RPD`) |",
        "| `google/gemma-4-26b-a4b-it` | Primary (`26B/4B` active MoE) | Google AI Studio + OpenRouter `:free` |",
        "| `google/gemma-4-31b-it` | Primary (`31B` dense) | Google AI Studio + OpenRouter `:free` |",
        "| `openai/gpt-oss-120b` | Tier-2 escalation (`117B`) | Groq free tier |",
        "| `gemini-3.8-flash` | Tier-2 escalation (frontier) | Google AI Studio free tier |",
        "",
        "## Big-Model Solo Baselines (`n = 1`, `T = 0.0`, all 450 questions)",
        "",
        "| Model | Accuracy (`95% LCB`) | Factual | Math | Reasoning |",
        "|---|---:|---:|---:|---:|",
    ]
    for m, b in big_out.items():
        bc = b["by_cat_pct"]
        md_lines.append(f"| `{b['label']}` | **{b['acc_pct']:.1f}%** (`>= {b['lcb95_pct']:.1f}%`) | {bc['factual']:.1f}% | {bc['math']:.1f}% | {bc['reasoning']:.1f}% |")

    md_lines += [
        "",
        "## Free-API Primary Models + Gate (`T = 0.7`, `n = 5`)",
        "",
        "| System | Calls/Q | Coverage | Acc. (`95% LCB`) | Big calls saved |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in models_out:
        md_lines.append(f"| **{m['model']}** solo *(labeled {m['n_labeled']}/450)* | `1.00` | `100.0%` | `{m['solo_acc_pct']:.1f}%` (`>= {m['solo_lcb95_pct']:.1f}%`) | — |")
        for row in m["zero_local_early_exit"]:
            md_lines.append(f"| {m['model']} — {row['rule']} *(no local models)* | `{row['calls_per_q']:.2f}` | `{row['coverage_pct']:.1f}%` | **`{row['accuracy_pct']:.1f}%`** (`>= {row['lcb95_pct']:.1f}%`) | `100%` (abstain) |")
        fw = m["fw_a030_ln2"]
        md_lines.append(f"| {m['model']} — `A0.30+LN2` abstain | `{fw['calls_per_q']:.2f}` | `{fw['coverage_pct']:.1f}%` | **`{fw['acc_pct']:.1f}%`** (`>= {fw['lcb95_pct']:.1f}%`) | `100%` (abstain) |")
        for mb, h in m["hybrids"].items():
            md_lines.append(f"| {m['model']} + `A0.30+LN2` → `{h['label']}` | `{fw['calls_per_q']:.2f}` + `{h['big_calls_pct']:.1f}%` big | **`100.0%`** | **`{h['hybrid_acc_pct']:.1f}%`** (`>= {h['hybrid_lcb95_pct']:.1f}%`) | **`{h['big_calls_saved_pct']:.1f}%`** (`+{h['recoveries']}/-{h['regressions']}`) |")

    (HERE / "README.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
