#!/usr/bin/env python3
"""Public web demo for the queryable interpretable novelty index (exp007).

Wraps FacetIndex (facet cards + per-facet kNN novelty) in a gradio app. Queries of the form
"about X and Y with a novel angle" / "about X but NOT Y" / "novel METHOD on a standard problem".
Each result shows its interpretable card (problem / method / mechanism) and WHERE its novelty sits.
"""
import sys
from pathlib import Path

import numpy as np
import gradio as gr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from query_demo import FacetIndex  # noqa: E402

ix = FacetIndex()
FACETS = ["(none)", "problem", "method", "mechanism", "recomb"]


def run_query(include, exclude, novel_facet, min_pct, top):
    inc = [s.strip() for s in (include or "").split(",") if s.strip()]
    exc = [s.strip() for s in (exclude or "").split(",") if s.strip()]
    if not inc:
        return "_Enter at least one topic in **Include** (comma-separated)._"
    novel_in = None if novel_facet == "(none)" else novel_facet
    try:
        res = ix.search(inc, exclude=exc, novel_in=novel_in, min_pct=int(min_pct), top=int(top))
    except Exception as e:  # noqa: BLE001
        return f"**error:** {e}"
    if len(res) == 0:
        return "_No matches — loosen the novelty percentile or broaden the topic._"
    head = f"**{len(res)} matches** · include={inc}" + (f" · exclude={exc}" if exc else "")
    head += f" · novel-in **{novel_in}** ≥ {int(min_pct)}pct" if novel_in else ""
    out = [head]
    for _, r in res.iterrows():
        nov = " · ".join(f"{f} {r[f'pct_{f}']:.0f}" for f in ["problem", "method", "mechanism"]
                         if not np.isnan(r[f"pct_{f}"]))
        out.append(
            f"### [{r['match']:.2f}] {r['title']}\n"
            f"<sub>{int(r['year'])} · {int(r['citation_count'])} cit · novelty pct: {nov} · "
            f"recomb {r['pct_recomb']:.0f}</sub>\n\n"
            f"**problem:** {r['problem']}\n\n**method:** {r['method']}\n\n**mechanism:** {r['mechanism']}")
    return "\n\n---\n\n".join(out)


EXAMPLES = [
    ["word embeddings, sentiment analysis", "", "mechanism", 80, 8],
    ["machine translation", "neural network deep learning", "(none)", 80, 8],
    ["word representation learning", "", "method", 85, 8],
    ["cross-lingual transfer, evaluation methodology", "", "recomb", 85, 8],
    ["question answering", "", "mechanism", 85, 8],
    ["text summarization", "", "method", 85, 8],
    ["coreference resolution", "", "mechanism", 80, 8],
    ["dialogue systems", "", "method", 85, 8],
    ["named entity recognition", "", "mechanism", 80, 8],
    ["dependency parsing", "", "mechanism", 85, 8],
    ["semantic role labeling", "", "method", 80, 8],
    ["topic modeling", "", "method", 80, 8],
    ["text classification", "deep learning neural network", "(none)", 80, 8],
    ["knowledge graph, question answering", "", "recomb", 85, 8],
    ["low-resource languages", "", "method", 80, 8],
    ["attention mechanism", "", "mechanism", 85, 8],
    ["reading comprehension", "", "mechanism", 85, 8],
    ["language model, syntax", "", "recomb", 85, 8],
    ["paraphrase detection", "", "method", 80, 8],
    ["summarization", "supervised learning", "mechanism", 85, 8],
]

DESC = ("Search ~5,200 ACL papers by **conceptual facets**, not keywords. Each paper was reduced "
        "to a card (problem / method / mechanism) and given a **novelty percentile per facet** "
        "(distance to prior work). Ask for a topic, optionally **exclude** one (hard veto), and "
        "**require novelty** in a chosen facet. Every hit shows *why it matched* and *where its "
        "novelty lives*. (`mechanism` = the how; `recomb` = atypical problem×method pairing.)")

HELP = """
### How to use — each control
- **Include topics** — comma-separated topics the paper should be *about*. Multiple terms = **AND**
  (the weakest-matching term governs the score). Matched *semantically* against each paper's
  domain / problem / method facets, not by keyword. *e.g.* `word embeddings, sentiment analysis`.
- **Exclude topic** — a topic to **forbid**; any paper matching it (semantic sim > 0.40 **or** the
  title contains the word) is dropped. *e.g.* `neural network deep learning` removes neural papers.
- **Require novelty in facet** — keep only papers whose **novelty percentile** in the chosen facet
  clears the slider. `mechanism` = a novel *how*; `recomb` = an atypical *problem × method* pairing;
  `problem` / `method` likewise; `(none)` = no novelty filter.
- **Min novelty percentile** (50–99) — the threshold for the facet above. Higher = stricter / more
  novel. Ignored when the facet is `(none)`.
- **# results** — how many cards to return (3–15).
- **Search** — runs the query. Or click an **example** below to auto-fill and run.

**Reading a result card:** `[match-score] title (year, citations)`, then the per-facet novelty
percentiles + recomb, then the **problem / method / mechanism** text — so you can see *why it
matched* and *where its novelty sits*. Higher match = closer to your include topics.

_Try:_ "machine translation" excluding "neural network", or "question answering" with novelty in
`mechanism` ≥ 85.
"""

with gr.Blocks(title="Conceptual-novelty faceted paper search") as demo:
    gr.Markdown("# 🔭 Conceptual-novelty faceted paper search\n" + DESC)
    with gr.Accordion("❓  How to use — click for the guide", open=False):
        gr.Markdown(HELP)
    with gr.Row():
        include = gr.Textbox(label="Include topics (comma-separated)",
                             value="word embeddings, sentiment analysis", scale=3)
        exclude = gr.Textbox(label="Exclude topic (hard veto)", value="", scale=2)
    with gr.Row():
        novel_facet = gr.Dropdown(FACETS, value="mechanism", label="Require novelty in facet")
        min_pct = gr.Slider(50, 99, value=80, step=1, label="Min novelty percentile")
        top = gr.Slider(3, 15, value=8, step=1, label="# results")
    btn = gr.Button("Search", variant="primary")
    out = gr.Markdown()
    btn.click(run_query, [include, exclude, novel_facet, min_pct, top], out)
    gr.Examples(EXAMPLES, [include, exclude, novel_facet, min_pct, top], out, run_query,
                cache_examples=False, label="Interesting example queries (click to run)")

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860, share=True)
