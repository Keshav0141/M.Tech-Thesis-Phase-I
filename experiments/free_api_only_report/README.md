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
| `gpt-oss-120b (117B)` | **82.7%** (`>= 79.5%`) | 75.3% | 96.0% | 76.7% |
| `Gemini 3.8 Flash` | **93.3%** (`>= 91.1%`) | 93.3% | 96.7% | 90.0% |

## Free-API Primary Models + Gate (`T = 0.7`, `n = 5`)

| System | Calls/Q | Coverage | Acc. (`95% LCB`) | Big calls saved |
|---|---:|---:|---:|---:|
| **Qwen3.8-27B** solo *(labeled 450/450)* | `1.00` | `100.0%` | `77.1%` (`>= 73.6%`) | — |
| Qwen3.8-27B — Ask 2 (2/2 agree) *(no local models)* | `2.00` | `81.8%` | **`87.5%`** (`>= 84.3%`) | `100%` (abstain) |
| Qwen3.8-27B — Early-stop 2->3 (3/3) *(no local models)* | `2.82` | `77.6%` | **`88.5%`** (`>= 85.3%`) | `100%` (abstain) |
| Qwen3.8-27B — Early-stop 5/5 seq. *(no local models)* | `4.33` | `69.8%` | **`91.7%`** (`>= 88.7%`) | `100%` (abstain) |
| Qwen3.8-27B — `A0.30+LN2` abstain | `3.64` | `70.0%` | **`90.8%`** (`>= 87.7%`) | `100%` (abstain) |
| Qwen3.8-27B + `A0.30+LN2` → `gpt-oss-120b (117B)` | `3.64` + `30.0%` big | **`100.0%`** | **`83.8%`** (`>= 80.6%`) | **`70.0%`** (`+37/-7`) |
| Qwen3.8-27B + `A0.30+LN2` → `Gemini 3.8 Flash` | `3.64` + `30.0%` big | **`100.0%`** | **`90.0%`** (`>= 87.4%`) | **`70.0%`** (`+64/-6`) |
| **Gemma-4-26B-A4B** solo *(labeled 450/450)* | `1.00` | `100.0%` | `86.4%` (`>= 83.5%`) | — |
| Gemma-4-26B-A4B — Ask 2 (2/2 agree) *(no local models)* | `2.00` | `90.2%` | **`91.1%`** (`>= 88.5%`) | `100%` (abstain) |
| Gemma-4-26B-A4B — Early-stop 2->3 (3/3) *(no local models)* | `2.90` | `87.6%` | **`92.1%`** (`>= 89.5%`) | `100%` (abstain) |
| Gemma-4-26B-A4B — Early-stop 5/5 seq. *(no local models)* | `4.63` | `83.6%` | **`93.4%`** (`>= 90.8%`) | `100%` (abstain) |
| Gemma-4-26B-A4B — `A0.30+LN2` abstain | `3.64` | `81.8%` | **`93.5%`** (`>= 91.0%`) | `100%` (abstain) |
| Gemma-4-26B-A4B + `A0.30+LN2` → `gpt-oss-120b (117B)` | `3.64` + `18.2%` big | **`100.0%`** | **`86.2%`** (`>= 83.3%`) | **`81.8%`** (`+14/-15`) |
| Gemma-4-26B-A4B + `A0.30+LN2` → `Gemini 3.8 Flash` | `3.64` + `18.2%` big | **`100.0%`** | **`91.3%`** (`>= 88.8%`) | **`81.8%`** (`+28/-6`) |
| **Gemma-4-31B** solo *(labeled 450/450)* | `1.00` | `100.0%` | `85.6%` (`>= 82.5%`) | — |
| Gemma-4-31B — Ask 2 (2/2 agree) *(no local models)* | `2.00` | `95.1%` | **`87.4%`** (`>= 84.4%`) | `100%` (abstain) |
| Gemma-4-31B — Early-stop 2->3 (3/3) *(no local models)* | `2.95` | `93.3%` | **`88.1%`** (`>= 85.2%`) | `100%` (abstain) |
| Gemma-4-31B — Early-stop 5/5 seq. *(no local models)* | `4.80` | `91.1%` | **`89.0%`** (`>= 86.1%`) | `100%` (abstain) |
| Gemma-4-31B — `A0.30+LN2` abstain | `3.64` | `88.9%` | **`89.2%`** (`>= 86.4%`) | `100%` (abstain) |
| Gemma-4-31B + `A0.30+LN2` → `gpt-oss-120b (117B)` | `3.64` + `11.1%` big | **`100.0%`** | **`85.8%`** (`>= 82.8%`) | **`88.9%`** (`+10/-9`) |
| Gemma-4-31B + `A0.30+LN2` → `Gemini 3.8 Flash` | `3.64` + `11.1%` big | **`100.0%`** | **`88.7%`** (`>= 85.9%`) | **`88.9%`** (`+17/-3`) |
