# Free-Hosted-API-Only Thesis Results

Strictly includes **only models available on free external APIs** (no paid-only APIs, no laptop GPU needed for inference).

## Verified Free API Stack

| Model | Role | Free API Provider(s) |
|---|---|---|
| `qwen/qwen3.8-27b` | Primary (`27B` dense) | Groq free tier (`100 RPD`) |
| `google/gemma-4-26b-a4b-it` | Primary (`26B/4B` active MoE) | Google AI Studio + OpenRouter `:free` |
| `google/gemma-4-31b-it` | Primary (`31B` dense) | Google AI Studio + OpenRouter `:free` |
| `openai/gpt-oss-120b` | Tier-2 escalation (`117B`) | Groq free tier |
| `gemini-3.8-flash` | Tier-2 escalation (frontier) | Google AI Studio free tier |

## Big-Model Solo Baselines (`n = 1`, `T = 0.0`, all 450 questions)

| Model | Accuracy (`95% LCB`) | Factual | Math | Reasoning |
|---|---:|---:|---:|---:|
| `gpt-oss-120b (117B)` | **82.6%** (`>= 79.3%`) | 73.8% | 96.0% | 76.7% |
| `Gemini 3.8 Flash` | **93.0%** (`>= 90.6%`) | 92.4% | 96.7% | 89.8% |

## Free-API Primary Models + Gate (`T = 0.7`, `n = 5`)

| System | Calls/Q | Coverage | Acc. (`95% LCB`) | Big calls saved |
|---|---:|---:|---:|---:|
| **Qwen3.8-27B** solo *(labeled 450/450)* | `1.00` | `100.0%` | `77.1%` (`>= 73.6%`) | — |
| Qwen3.8-27B — Ask 2 (2/2 agree) *(no local models)* | `2.00` | `81.8%` | **`87.5%`** (`>= 84.3%`) | `100%` (abstain) |
| Qwen3.8-27B — Early-stop 2->3 (3/3) *(no local models)* | `2.82` | `77.6%` | **`88.5%`** (`>= 85.3%`) | `100%` (abstain) |
| Qwen3.8-27B — Early-stop 5/5 seq. *(no local models)* | `4.33` | `69.8%` | **`91.7%`** (`>= 88.7%`) | `100%` (abstain) |
| Qwen3.8-27B — `A0.30+LN2` abstain | `3.64` | `70.0%` | **`90.8%`** (`>= 87.7%`) | `100%` (abstain) |
| Qwen3.8-27B + `A0.30+LN2` → `gpt-oss-120b (117B)` | `3.64` + `30.0%` big | **`100.0%`** | **`83.6%`** (`>= 80.3%`) | **`70.0%`** (`+31/-6`) |
| Qwen3.8-27B + `A0.30+LN2` → `Gemini 3.8 Flash` | `3.64` + `30.0%` big | **`100.0%`** | **`89.5%`** (`>= 86.8%`) | **`70.0%`** (`+56/-6`) |
| **Gemma-4-26B-A4B** solo *(labeled 433/450)* | `1.00` | `100.0%` | `86.4%` (`>= 83.4%`) | — |
| Gemma-4-26B-A4B — Ask 2 (2/2 agree) *(no local models)* | `2.00` | `91.0%` | **`90.9%`** (`>= 88.1%`) | `100%` (abstain) |
| Gemma-4-26B-A4B — Early-stop 2->3 (3/3) *(no local models)* | `2.90` | `88.2%` | **`91.9%`** (`>= 89.2%`) | `100%` (abstain) |
| Gemma-4-26B-A4B — Early-stop 5/5 seq. *(no local models)* | `4.63` | `84.1%` | **`93.1%`** (`>= 90.5%`) | `100%` (abstain) |
| Gemma-4-26B-A4B — `A0.30+LN2` abstain | `3.64` | `82.4%` | **`93.3%`** (`>= 90.7%`) | `100%` (abstain) |
| Gemma-4-26B-A4B + `A0.30+LN2` → `gpt-oss-120b (117B)` | `3.64` + `18.2%` big | **`100.0%`** | **`86.4%`** (`>= 83.4%`) | **`81.8%`** (`+11/-12`) |
| Gemma-4-26B-A4B + `A0.30+LN2` → `Gemini 3.8 Flash` | `3.64` + `18.2%` big | **`100.0%`** | **`91.1%`** (`>= 88.5%`) | **`81.8%`** (`+25/-6`) |
| **Gemma-4-31B** solo *(labeled 429/450)* | `1.00` | `100.0%` | `84.8%` (`>= 81.7%`) | — |
| Gemma-4-31B — Ask 2 (2/2 agree) *(no local models)* | `2.00` | `95.1%` | **`86.8%`** (`>= 83.7%`) | `100%` (abstain) |
| Gemma-4-31B — Early-stop 2->3 (3/3) *(no local models)* | `2.95` | `93.7%` | **`87.6%`** (`>= 84.5%`) | `100%` (abstain) |
| Gemma-4-31B — Early-stop 5/5 seq. *(no local models)* | `4.80` | `91.6%` | **`88.5%`** (`>= 85.6%`) | `100%` (abstain) |
| Gemma-4-31B — `A0.30+LN2` abstain | `3.64` | `89.5%` | **`88.8%`** (`>= 85.8%`) | `100%` (abstain) |
| Gemma-4-31B + `A0.30+LN2` → `gpt-oss-120b (117B)` | `3.64` + `11.1%` big | **`100.0%`** | **`85.4%`** (`>= 82.2%`) | **`88.9%`** (`+10/-8`) |
| Gemma-4-31B + `A0.30+LN2` → `Gemini 3.8 Flash` | `3.64` + `11.1%` big | **`100.0%`** | **`88.2%`** (`>= 85.3%`) | **`88.9%`** (`+15/-2`) |
