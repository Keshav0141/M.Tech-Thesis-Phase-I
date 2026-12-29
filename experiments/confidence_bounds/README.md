# Finite-Sample Confidence Bounds (Isolated Experiment)

Delivers formal, distribution-free guarantees matching the thesis title *"Confidence Bounds for Large Language Models via Ensemble Uncertainty Quantification."*
Read-only over `data/`, `results/`, `track2/outputs/`; zero API calls.

- Script: `run_bounds.py`
- Data/JSON: `bounds_results.json`
- Figures: `confidence_bounds_curve.png`, `reliability_with_ci.png`
- Policy: first answer (sample 0) vs GT, `n = 450` (`347` correct / `103` wrong, `22.9%` base error rate).

## 1. Exact 1-sided 95% Clopper–Pearson bounds

For a fixed rule accepting `n` exchangeable questions with `e` errors:
`U_delta(e, n) = Beta^{-1}(1 - delta; e + 1, n - e)` (true error rate `R <= U_delta`, selective accuracy `>= 1 - U_delta`, with probability `>= 1 - delta`).

| Operating point | Coverage (accepted) | Emp. acc. (err.) | 95% err. UCB | 95% acc. LCB | Calls |
|---|---:|---:|---:|---:|---:|
| No check (accept all) | 100.0% (450) | 77.1% (22.9%) | 26.4% | 73.6% | 450 |
| Mid-review (`P2+MED`) | 85.3% (384) | 82.8% (17.2%) | 20.7% | 79.3% | 1,291 |
| Post-review (`A0.30+LN2`) | **70.0% (315)** | **90.8% (9.2%)** | **12.3%** | **87.7%** | **1,640** |
| Post-review (`A0.30+PPL10`) | 73.3% (330) | 89.4% (10.6%) | 13.8% | 86.2% | 1,500 |
| `k = 5` on all 450 | 69.8% (314) | 91.7% (8.3%) | 11.3% | 88.7% | 2,250 |

`A0.30+LN2` comes within **1.0 pp** of always-5-sample `k=5` on the exact 95% lower bound (`87.7%` vs `88.7%`) at identical coverage (`70.0%` vs `69.8%`) while using **610 fewer calls (27% cheaper)**.

## 2. Learn-then-Test (LTT) Selective Risk Control

Uses Fixed Sequence Testing (Angelopoulos et al., 2021) from strictest to loosest pre-fixed threshold with exact 1-sided binomial p-values `P(Binomial(n, alpha) <= e) <= delta` (`delta = 0.05`). No distributional assumption beyond exchangeability; no Bonferroni penalty.

Evaluated on **500 stratified 50/50 calibration/test splits** (`n_cal = 225 -> n_test = 225`):

- At **alpha = 15%** (`>= 85%` certified accuracy):
  - `Framework A0.30+LN2 + k/5`: **100.0% certified**, `62.3%` test coverage, `8.4%` mean test error (`p95 = 10.8%`), **`0.0%` test violation**, **`3.65` calls/Q** (vs `5.0` for TF-IDF and `k/5`).
  - `Word overlap (TF-IDF)`: `99.8%` certified, `63.4%` test coverage, `9.0%` mean test error, `1.8%` violation, `5.0` calls/Q.
  - `Agreement k/5`: `94.8%` certified, `69.9%` test coverage, `8.4%` mean test error, `0.2%` violation, `5.0` calls/Q.
- At **alpha = 10%** (`>= 90%` certified accuracy): `n_cal = 225` is slightly under-powered for `k=5` alone (only 5/500 lucky splits pass, showing why sample size matters), while `TF-IDF` certifies in `53.2%` of splits (`42.2%` cov, `0.0%` violation) and `Framework A0.30+LN2 + TF-IDF` certifies in `21.6%` (`47.3%` cov, `0.0%` violation, `3.63` calls/Q).
- At **alpha = 5%**: not certifiable on `n_cal = 225` or `n = 450` (needs more data and/or a stronger uncertainty signal).

## 3. Reliability with exact 95% Clopper–Pearson CIs

| `k` matching answer 1 | `n` | Emp. acc. | 95% 2-sided CI | 1-sided 95% LB |
|---:|---:|---:|---:|---:|
| 1 (`0.2`) | 42 | 9.5% | `[2.7%, 22.6%]` | 3.3% |
| 2 (`0.4`) | 16 | 56.2% | `[29.9%, 80.2%]` | 33.3% |
| 3 (`0.6`) | 31 | 58.1% | `[39.1%, 75.4%]` | 41.8% |
| 4 (`0.8`) | 47 | 59.6% | `[44.3%, 73.6%]` | 46.5% |
| 5 (`1.0`) | 314 | 91.7% | `[88.1%, 94.5%]` | 88.7% |

Note: bins `k = 2, 3, 4` have heavily overlapping CIs and similar empirical accuracy (`56%–60%`), whereas `k = 1` (`9.5%`) and `k = 5` (`91.7%`) separate sharply.
