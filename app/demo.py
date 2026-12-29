"""Browser demo.  Run from the repository root:  python -m app.demo   (opens http://127.0.0.1:7860)
FRAMEWORK_BACKEND=replay python -m app.demo   uses the saved answers (no GPU, no API key)."""
import os
import random

import gradio as gr

from app.framework import load

fw = load(os.getenv("FRAMEWORK_BACKEND", "auto"))
COLOURS = {"accept": "#1e7b4f", "verify": "#b7791f", "withhold": "#a33a3a"}
LABELS = {"accept": "ACCEPTED", "verify": "CHECK BEFORE USE", "withhold": "WITHHELD"}


def run(question):
    if not question.strip():
        return "", ""
    try:
        r = fw.ask(question)
    except KeyError:
        return "<b>Replay mode only knows the 450 evaluation questions.</b> Pick one with the Random button.", ""
    head = (f"<div style='padding:10px;border-radius:6px;background:{COLOURS[r.decision]};color:white;font-size:18px'>"
            f"<b>{LABELS[r.decision]}</b> &nbsp; {r.answer or ''}</div><p>{r.reason}</p>")
    rows = [("Step 1  domain", f"{r.domain}  (scores {r.domain_scores})"),
            ("Step 2  difficulty", f"{r.difficulty}  (NLL {r.nll})" if r.nll is not None else "not reached"),
            ("Step 3  arithmetic", str(r.arithmetic) if r.arithmetic else "not applicable"),
            ("Step 4  agreement", f"{r.agreement}  {r.answers}" if r.agreement else "not applicable"),
            ("Cost", f"{r.model_calls} model call(s), {r.tokens} tokens, {r.latency_s} s, backend {r.backend}")]
    table = "| | |\n|---|---|\n" + "\n".join(f"| {a} | {b} |" for a, b in rows)
    return head, table


with gr.Blocks(title="Confidence-aware LLM answering") as demo:
    gr.Markdown("## Confidence-aware LLM answering\nAccept, check before use, or withhold an LLM answer, spending extra model calls only on hard questions.")
    q = gr.Textbox(label="Question", lines=3)
    with gr.Row():
        go = gr.Button("Ask", variant="primary")
        rnd = gr.Button("Random evaluation question") if hasattr(fw.b, "questions") else None
    out, details = gr.HTML(), gr.Markdown()
    go.click(run, q, [out, details]); q.submit(run, q, [out, details])
    if rnd:
        rnd.click(lambda: random.choice(fw.b.questions()), None, q)

if __name__ == "__main__":
    demo.launch()
