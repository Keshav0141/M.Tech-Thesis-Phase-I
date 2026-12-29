"""Confidence-aware answering: the post-review framework as one callable pipeline.

Step 1  domain check   MiniLM embedding vs the stored reference set; best domain score < 0.30 -> out of domain (withhold)
Step 2  difficulty     per-token NLL of the question under Qwen2.5-1.5B; NLL <= ln 2 -> easy (1 answer, accept)
Step 3  arithmetic     hard math answers: recompute every "a op b = c" step; an error in answer 1 -> verify
Step 4  agreement      hard questions: 4 more answers (5 in total); all 5 agree -> accept, otherwise -> verify
Decisions: accept (return the answer), verify (return it flagged for checking), withhold (no answer).

Two backends:
  live    real models: MiniLM + Qwen2.5-1.5B on the laptop (GPU if present), answers from Groq (key in .env)
  replay  the 450 evaluation questions only: saved embeddings, NLL and the saved temperature-0.7 answers;
          needs no GPU, no API key and no internet (used for the demo fallback and the regression test)
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scoring"))
import config  # noqa: E402
import uq_common as uq  # noqa: E402

DOMAINS = ["factual", "math", "reasoning"]
K_NEAREST = 5
DOMAIN_MIN_COSINE = 0.30          # fixed, not derived from data
HARD_MIN_NLL = math.log(2)        # average per-token probability below 0.5
N_ANSWERS_HARD = 5
TEMPERATURE = 0.7                 # post-review experiment: 0.5 and 0.3 caught fewer wrong answers
OUT = ROOT / "track2/outputs"
LOG_PATH = Path(__file__).parent / "requests_log.jsonl"


# ---------------------------------------------------------------- helpers shared with the evaluation code
def normalise(x):
    if isinstance(x, (int, float)):
        return round(float(x), 4)
    s = re.sub(r"[^a-z0-9 ]", " ", str(x).lower()); s = re.sub(r"\b(the|a|an)\b", " ", s)
    return " ".join(s.split())


def extract(domain: str, text: str):
    if domain == "math":
        return uq.extract_number(text)
    if domain == "reasoning":
        return uq.extract_yes_no(text)
    a = uq.extract_final(text) or text
    return a.strip()[:200] if a else None


_NUMERIC = re.compile(r"^[\d\.\s\+\-\*/\(\)]+$")


def _clean(s: str) -> str:
    s = re.sub(r"\\text\{[^}]*\}", " WORD ", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    for a, b in ((r"\times", "*"), ("×", "*"), (r"\cdot", "*"), ("·", "*"), (r"\div", "/"), ("÷", "/"), (r"\left", ""),
                 (r"\right", ""), (r"\$", ""), ("$", ""), (r"\,", ""), ("**", ""), ("{", "("), ("}", ")"), ("−", "-")):
        s = s.replace(a, b)
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s); s = re.sub(r"(\d+(?:\.\d+)?)\s*\\?%", r"(\1*0.01)", s)
    return s.strip().rstrip(".:,;")


def _eval(expr: str):
    if not expr or not _NUMERIC.match(expr) or not re.search(r"\d", expr):
        return None
    try:
        return float(eval(expr, {"__builtins__": {}}, {}))  # characters restricted to digits and operators
    except Exception:
        return None


def arithmetic_check(text: str):
    """Same rule as track2/verify_arithmetic.py: returns (steps checked, list of wrong steps)."""
    steps, wrong = 0, []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line)
        if "=" not in line or "\\approx" in line or "≈" in line:
            continue
        parts = [_clean(p) for p in re.split(r"(?<![<>!])=(?!=)", line)]
        for left, right in zip(parts, parts[1:]):
            if not re.search(r"[\+\-\*/]", left):
                continue
            lv, rv = _eval(left), _eval(right)
            if lv is None or rv is None:
                continue
            steps += 1
            pct = "*0.01)" in right
            if not any(abs(lv - t) <= max(0.011, 0.005 * abs(t)) for t in ([rv, rv * 100] if pct else [rv])):
                wrong.append(f"{left} = {right} (computes to {lv:g})")
    return steps, wrong


# ---------------------------------------------------------------- result
@dataclass
class Result:
    question: str
    decision: str                     # accept | verify | withhold
    reason: str
    answer: str | None = None
    domain: str | None = None
    domain_scores: dict = field(default_factory=dict)
    nll: float | None = None
    difficulty: str | None = None
    answers: list = field(default_factory=list)
    agreement: str | None = None
    arithmetic: dict | None = None
    model_calls: int = 0
    tokens: int = 0
    latency_s: float = 0.0
    backend: str = ""

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- backends
class LiveBackend:
    name = "live"

    def __init__(self, model: str | None = None):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.etok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.enc = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(self.device).eval()
        self.ltok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
        self.lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B", torch_dtype=dtype).to(self.device).eval()
        from groq import Groq
        self.client = Groq(api_key=config.get_groq_api_key(), max_retries=2)
        self.model = model or config.GROQ_DEFAULT_MODEL

    def embed(self, q: str) -> np.ndarray:
        with self.torch.no_grad():
            b = self.etok([q], padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)
            h = self.enc(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
            v = self.torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1)
        return v[0].cpu().numpy()

    def nll(self, q: str) -> float:
        """Same as track2/kaggle/question_nll_embed.py: mean NLL of the question tokens after the prefix 'Question:'."""
        with self.torch.no_grad():
            pre = self.ltok("Question:", add_special_tokens=False)["input_ids"]
            if self.ltok.bos_token_id is not None:
                pre = [self.ltok.bos_token_id] + pre
            ids = self.torch.tensor([pre + self.ltok(" " + q.strip(), add_special_tokens=False)["input_ids"]], device=self.device)
            logp = self.torch.log_softmax(self.lm(ids).logits.float()[0, :-1], dim=-1)
            tok = -logp.gather(1, ids[0, 1:, None])[:, 0]
        return float(tok[len(pre) - 1:].mean())

    def answer(self, q: str, domain: str, k: int):
        kw = dict(model=self.model, temperature=TEMPERATURE, max_tokens=config.MAX_TOKENS_BY_CATEGORY[domain],
                  messages=[{"role": "system", "content": config.CATEGORY_INSTRUCTIONS[domain]}, {"role": "user", "content": q}])
        if any(self.model.startswith(p) for p in config.REASONING_EFFORT_MODELS):
            kw["reasoning_effort"] = config.GROQ_REASONING_EFFORT
        r = self.client.chat.completions.create(**kw)
        return r.choices[0].message.content or "", (r.usage.total_tokens if r.usage else 0), domain


class ReplayBackend:
    """Saved data for the 450 evaluation questions; raises KeyError for any other question."""
    name = "replay"

    def __init__(self):
        import pandas as pd
        ds = json.load(open(ROOT / "data/dataset.json", encoding="utf-8"))
        self.qid = {q["question_text"].strip(): q["question_id"] for q in ds}
        self.cat = {q["question_id"]: q["category"] for q in ds}
        z = np.load(OUT / "question_emb.npz", allow_pickle=True); self.emb = dict(zip(z["ids"], z["emb"]))
        t = pd.read_csv(OUT / "question_nll.csv"); self.nlls = t[t.ref_model == "Qwen/Qwen2.5-1.5B"].set_index("question_id").mean_nll.to_dict()
        self.ans = {}
        for line in open(ROOT / "logs/generations.jsonl", encoding="utf-8"):
            r = json.loads(line)
            if r["status"] == "ok" and r["question_id"] in self.emb:
                self.ans.setdefault(r["question_id"], {})[r["sample_id"]] = (r["response_text"], (r.get("token_usage") or {}).get("total_tokens", 0))

    def questions(self):
        return list(self.qid)

    def _id(self, q):
        return self.qid[q.strip()]

    def embed(self, q):
        return self.emb[self._id(q)]

    def nll(self, q):
        return float(self.nlls[self._id(q)])

    def answer(self, q, domain, k):
        # the saved answers were generated with the prompt of the true category, so they are read with it too
        text, tok = self.ans[self._id(q)][k]
        return text, tok, self.cat[self._id(q)]


# ---------------------------------------------------------------- the pipeline
class Framework:
    def __init__(self, backend):
        self.b = backend
        z = np.load(OUT / "bank_emb.npz", allow_pickle=True)
        self.ref = {d: z["emb"][z["domain"] == d] for d in DOMAINS}

    def ask(self, question: str, log: bool = True) -> Result:
        t0 = time.time(); q = question.strip()
        r = Result(question=q, decision="withhold", reason="", backend=self.b.name)
        # Step 1
        v = self.b.embed(q)
        scores = {d: float(np.sort(self.ref[d] @ v)[-K_NEAREST:].mean()) for d in DOMAINS}
        r.domain_scores = {d: round(x, 3) for d, x in scores.items()}
        r.domain = max(scores, key=scores.get)
        if scores[r.domain] < DOMAIN_MIN_COSINE:
            r.reason = f"Out of domain: best similarity {r.domain_scores[r.domain]:.2f} < {DOMAIN_MIN_COSINE}"
            return self._done(r, t0, log)
        # Step 2
        r.nll = round(self.b.nll(q), 3)
        r.difficulty = "hard" if r.nll > HARD_MIN_NLL else "easy"
        n = 1 if r.difficulty == "easy" else N_ANSWERS_HARD
        texts = []
        for k in range(n):
            text, tok, used = self.b.answer(q, r.domain, k)
            texts.append(text); r.tokens += tok; r.model_calls += 1
        r.answers = [extract(used, t) for t in texts]
        first = r.answers[0]
        r.answer = None if first is None else (f"{first:g}" if isinstance(first, float) else str(first))
        if r.difficulty == "easy":
            r.decision, r.reason = "accept", f"Easy question (NLL {r.nll:.2f} <= ln 2): one answer, accepted"
            return self._done(r, t0, log)
        # Step 3
        if used == "math":
            steps, wrong = arithmetic_check(texts[0])
            r.arithmetic = {"steps_checked": steps, "wrong_steps": wrong}
            if wrong:
                r.decision, r.reason = "verify", f"Arithmetic error in answer 1: {wrong[0]}"
                return self._done(r, t0, log)
        # Step 4
        got = [normalise(a) for a in r.answers if a not in (None, "")]
        agree = len(got) == N_ANSWERS_HARD and len(set(got)) == 1
        r.agreement = f"{sum(g == normalise(first) for g in got) if first not in (None, '') else 0}/{N_ANSWERS_HARD} equal answer 1"
        r.decision = "accept" if agree else "verify"
        r.reason = "Hard question, all 5 answers agree: accepted" if agree else "Hard question, the 5 answers disagree: check before use"
        return self._done(r, t0, log)

    @staticmethod
    def _done(r, t0, log):
        r.latency_s = round(time.time() - t0, 3)
        if log:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "backend": r.backend, "domain": r.domain,
                                    "difficulty": r.difficulty, "decision": r.decision, "model_calls": r.model_calls,
                                    "tokens": r.tokens, "latency_s": r.latency_s}) + "\n")
        return r


def load(backend: str = "auto") -> Framework:
    if backend in ("live", "auto"):
        try:
            return Framework(LiveBackend())
        except Exception as e:  # missing GPU libraries, model download or API key
            if backend == "live":
                raise
            print(f"[framework] live backend unavailable ({type(e).__name__}: {e}); using replay")
    return Framework(ReplayBackend())
