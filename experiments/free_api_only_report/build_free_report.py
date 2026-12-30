"""Free-hosted-API-only thesis summary (zero paid APIs, zero local GPU required).

Strictly includes ONLY models currently verified available on free external APIs:
  Under-30B primary models:
    - Qwen3.8-27B          (Groq free tier)
    - Gemma-4-26B-A4B MoE  (Google AI Studio + OpenRouter :free)
  Big Tier-2 escalation models:
    - openai/gpt-oss-120b  (Groq free tier)
    - gemini-3.8-flash     (Google AI Studio free tier)

Excludes paid-only APIs (e.g. Claude) and models without free hosted APIs
(Llama-3.1-8B, Gemma-3-27B).

Reads existing cached results (read-only, zero API calls):
  - experiments/small_to_big_eval/results.json
  - experiments/adaptive_early_exit/results.json
Outputs:
  - experiments/free_api_only_report/free_api_summary.json
  - experiments/free_api_only_report/free_api_summary.png
  - experiments/free_api_only_report/README.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

s2b = json.loads((ROOT / "experiments/small_to_big_eval/results.json").read_text(encoding="utf-8"))
ee = json.loads((ROOT / "experiments/adaptive_early_exit/results.json").read_text(encoding="utf-8"))

FREE_SMALL = {
    "Qwen3.8-27B (27B)": ("Qwen3.8-27B", "Groq free tier"),
    "Gemma-4-26B-A4B\n(26B/4B MoE)": ("Gemma-4-26B-A4B", "Google AI Studio / OpenRouter :free"),
}
FREE_BIG = {
    "openai/gpt-oss-120b": ("gpt-oss-120b (117B)", "Groq free tier"),
    "google/gemini-3.8-flash": ("Gemini 3.8 Flash", "Google AI Studio free tier"),
}

models_out = []
for s_key, (ee_key, api_src) in FREE_SMALL.items():
    r = next(x for x in s2b["small_models"] if x["model"] == s_key)
    hyb = {
        m_big: {
            "label": FREE_BIG[m_big][0],
            "api": FREE_BIG[m_big][1],
            **r["hybrids"][m_big],
        }
        for m_big in FREE_BIG
    }
    models_out.append({
        "model": ee_key,
        "free_api": api_src,
        "n_labeled": r["n_labeled"],
        "solo_acc_pct": r["solo_acc_pct"],
        "solo_lcb95_pct": r["solo_lcb95_pct"],
        "fw_a030_ln2": {
            "calls_per_q": round(r["fw_small_calls"] / r["n_total"], 2),
            "coverage_pct": r["fw_coverage_pct"],
            "acc_pct": r["fw_acc_pct"],
            "lcb95_pct": r["fw_lcb95_pct"],
            "wrong_caught": r["fw_wrong_caught"],
            "recall_pct": r["fw_recall_pct"],
            "needs_local_models": True,
        },
        "zero_local_early_exit": [
            {**row, "needs_local_models": False}
            for row in ee[ee_key]
            if row["rule"] in ("Ask 2 (2/2 agree)", "Early-stop 2->3 (3/3)", "Early-stop 5/5 seq.")
        ],
        "auroc_k_agree": r["auroc_k_agree"],
        "hybrids": hyb,
    })

big_out = {
    m: {"label": lbl, "api": api, **s2b["oracles"][m]}
    for m, (lbl, api) in FREE_BIG.items()
}

summary = {
    "policy": "Strictly free hosted APIs only (zero paid APIs, zero laptop GPU required for inference).",
    "primary_under_30b": models_out,
    "tier2_big_models": big_out,
}
(HERE / "free_api_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

# Build clean side-by-side plot: (A) Small -> Big Free API Accuracy, (B) Zero-Local Early-Exit Pareto
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8))

# Panel A: Small + gate vs Big solo (free APIs only)
ax = axes[0]
labels = [m["model"] for m in models_out]
x = np.arange(len(labels))
w = 0.20
solo = [m["solo_acc_pct"] for m in models_out]
hyb_120 = [m["hybrids"]["openai/gpt-oss-120b"]["hybrid_acc_pct"] for m in models_out]
hyb_gem = [m["hybrids"]["google/gemini-3.8-flash"]["hybrid_acc_pct"] for m in models_out]
abstain = [m["fw_a030_ln2"]["acc_pct"] for m in models_out]

b1 = ax.bar(x - 1.5 * w, solo, w, color="#9aa5b1", label="Small solo (450 calls)")
b2 = ax.bar(x - 0.5 * w, hyb_120, w, color="#2e7d5b", label="-> gpt-oss-120b (100% cov)")
b3 = ax.bar(x + 0.5 * w, hyb_gem, w, color="#7b61a8", label="-> Gemini 3.8 Flash (100% cov)")
b4 = ax.bar(x + 1.5 * w, abstain, w, color="#1f3b73", label="Abstain (A0.30+LN2)")
for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.6, fontweight="bold")
ax.axhline(big_out["openai/gpt-oss-120b"]["acc_pct"], color="#c8553d", ls="--", lw=1.4, label=f"gpt-oss-120b solo ({big_out['openai/gpt-oss-120b']['acc_pct']:.1f}%)")
ax.axhline(big_out["google/gemini-3.8-flash"]["acc_pct"], color="#444", ls=":", lw=1.4, label=f"Gemini 3.8 Flash solo ({big_out['google/gemini-3.8-flash']['acc_pct']:.1f}%)")
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=10)
ax.set_ylabel("Accuracy (%)")
ax.set_ylim(68, 100)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
ax.set_title("Free-API Small-to-Big Results (T = 0.7)")

# Panel B: Zero-local-model accuracy vs calls/Q (ready for pure web UI!)
ax = axes[1]
colors = {"Qwen3.8-27B": "#1f3b73", "Gemma-4-26B-A4B": "#2e7d5b"}
for m in models_out:
    pts = [(1.0, m["solo_acc_pct"], "1")]
    for row in m["zero_local_early_exit"]:
        tag = "2/2" if "Ask 2" in row["rule"] else ("2->3" if "2->3" in row["rule"] else "5/5*")
        pts.append((row["calls_per_q"], row["accuracy_pct"], tag))
    pts.sort(key=lambda t: t[0])
    c = colors[m["model"]]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, lw=2.2, markersize=7, label=f"{m['model']} (no local models!)")
    for cx, cy, tag in pts:
        ax.annotate(tag, (cx, cy), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=8, color=c)
ax.axhline(big_out["google/gemini-3.8-flash"]["acc_pct"], color="#444", ls=":", lw=1.4, label=f"Gemini 3.8 Flash solo ({big_out['google/gemini-3.8-flash']['acc_pct']:.1f}%)")
ax.axhline(big_out["openai/gpt-oss-120b"]["acc_pct"], color="#c8553d", ls="--", lw=1.4, label=f"gpt-oss-120b solo ({big_out['openai/gpt-oss-120b']['acc_pct']:.1f}%)")
ax.set_xlabel("Avg. free API calls per question (lower = cheaper)")
ax.set_ylabel("Accepted accuracy (%)")
ax.set_xlim(0.7, 5.1)
ax.set_ylim(75, 97)
ax.grid(alpha=0.25)
ax.legend(frameon=False, fontsize=7.6, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
ax.set_title("Zero-Local-Model Early-Exit (Pure Web UI Ready)")

fig.tight_layout()
fig.subplots_adjust(bottom=0.25)
fig.savefig(HERE / "free_api_summary.png", dpi=160)
plt.close(fig)

# Clean markdown summary
md_lines = [
    "# Free-Hosted-API-Only Thesis Results",
    "",
    "Strictly includes **only models available on free external APIs** (no paid-only APIs, no laptop GPU needed for inference).",
    "",
    "## Verified Free API Stack",
    "",
    "| Model | Role | Free API Provider(s) |",
    "|---|---|---|",
    "| `google/gemma-4-26b-a4b-it` | Under-30B primary (MoE, 4B active) | Google AI Studio + OpenRouter `:free` |",
    "| `qwen/qwen3.8-27b` | Under-30B primary (dense) | Groq free tier (`100 RPD`) |",
    "| `openai/gpt-oss-120b` | Tier-2 escalation (117B) | Groq free tier |",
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
    "## Under-30B Free-API Models + Gate (`T = 0.7`, `n = 5`)",
    "",
    "| System | Calls/Q | Coverage | Acc. (`95% LCB`) | Big calls saved |",
    "|---|---:|---:|---:|---:|",
]
for m in models_out:
    md_lines.append(f"| **{m['model']}** solo | `1.00` | `100.0%` | `{m['solo_acc_pct']:.1f}%` (`>= {m['solo_lcb95_pct']:.1f}%`) | — |")
    for row in m["zero_local_early_exit"]:
        md_lines.append(f"| {m['model']} — {row['rule']} *(no local models)* | `{row['calls_per_q']:.2f}` | `{row['coverage_pct']:.1f}%` | **`{row['accuracy_pct']:.1f}%`** (`>= {row['lcb95_pct']:.1f}%`) | `100%` (abstain) |")
    fw = m["fw_a030_ln2"]
    md_lines.append(f"| {m['model']} — `A0.30+LN2` abstain | `{fw['calls_per_q']:.2f}` | `{fw['coverage_pct']:.1f}%` | **`{fw['acc_pct']:.1f}%`** (`>= {fw['lcb95_pct']:.1f}%`) | `100%` (abstain) |")
    for m_big, h in m["hybrids"].items():
        md_lines.append(f"| {m['model']} + `A0.30+LN2` → `{h['label']}` | `{fw['calls_per_q']:.2f}` + `{h['big_calls_pct']:.1f}%` big | **`100.0%`** | **`{h['hybrid_acc_pct']:.1f}%`** (`>= {h['hybrid_lcb95_pct']:.1f}%`) | **`{h['big_calls_saved_pct']:.1f}%`** (`+{h['recoveries']}/-{h['regressions']}`) |")

md_lines += [
    "",
    "> **UI deployment note:** `Ask 2 (2/2)` and `Early-stop 2->3` / `5/5` require **zero local models** (no MiniLM, no Qwen2.5-1.5B, no GPU), so a hosted single-user web UI runs 100% on free external APIs.",
]
(HERE / "README.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
print("Wrote free_api_summary.json, free_api_summary.png, README.md")
print("\n".join(md_lines))
