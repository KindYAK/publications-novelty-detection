#!/usr/bin/env python3
"""Public web demo over ALL ~442K arXiv papers (cs.CL/CV/LG/AI).

Search by free-text topic (optional), the 4-class label, one of 10 named topics, and arXiv field — then
SORT by any geometric axis (originatorness / novelty-vs-prior / frac-after / earliness / impact / relevance).
Leave the text box empty to BROWSE a topic ranked purely by a geometric feature. All axes citation-free
except 'impact'. ~100 ms / query over 442K. Free-text needs OPENAI_API_KEY (like the exp007 demo)."""
import sys
from pathlib import Path

import gradio as gr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from allcorpus_index import AllCorpusIndex, CLASSES, TOPICS, SORTS  # noqa: E402

ix = AllCorpusIndex()
CLS_OPTS = ["все"] + CLASSES
TOPIC_OPTS = ["все"] + TOPICS
FIELD_OPTS = ["все", "cs.CL", "cs.CV", "cs.LG", "cs.AI"]
SORT_OPTS = list(SORTS.keys())
BADGE = {"EARTH-QUAKER": "🌋 EARTH-QUAKER", "FORGOTTEN-PIONEER": "🕯️ FORGOTTEN-PIONEER",
         "POPULAR-DERIV": "📈 POPULAR-DERIV", "ordinary": "· ordinary"}


def run_query(include, exclude, only_class, only_topic, only_field, sort_by, top):
    inc = [s.strip() for s in (include or "").split(",") if s.strip()]
    exc = [s.strip() for s in (exclude or "").split(",") if s.strip()]
    if not inc and only_topic == "все" and only_class == "все":
        return "_Введите тему в **Include**, или выберите **Тему**/**Класс** для просмотра по геометрии._"
    try:
        res = ix.query(include=inc, exclude=exc, only_class=only_class, only_topic=only_topic,
                       only_field=only_field, sort_by=sort_by, top=int(top))
    except Exception as e:  # noqa: BLE001
        return (f"**error:** {e}\n\n_Для свободного текста нужен `OPENAI_API_KEY` в окружении "
                f"(как в exp007). Без него — оставьте Include пустым и листайте по Теме/Классу/сортировке._")
    if len(res) == 0:
        return "_Нет совпадений — ослабьте фильтры (класс/тема/область) или расширьте тему._"
    srt = SORTS.get(sort_by, "match")
    head = (f"**{len(res)} результатов**, сортировка: *{sort_by}*"
            + (f" · include={inc}" if inc else " · *(без текста — чистый просмотр по геометрии)*")
            + (f" · exclude={exc}" if exc else "")
            + (f" · класс **{only_class}**" if only_class != "все" else "")
            + (f" · тема **{only_topic}**" if only_topic != "все" else "")
            + (f" · область **{only_field}**" if only_field != "все" else ""))
    out = [head]
    for _, r in res.iterrows():
        ms = f"[{r['match']:.2f}] " if inc else ""
        ly = r["lead_years"]; lead_s = f"{ly:+.1f}y" if ly == ly else "—"   # ly==ly is False for NaN
        wk = r["wake"]; wake_s = f"{wk:.2f}" if wk == wk else "—"
        out.append(
            f"### {ms}{BADGE.get(r['class'], r['class'])} — {r['title']}\n"
            f"<sub>{r['year']} · {r['field']} · "
            f"оригинаторность **{r['originator']:.2f}** (v2 **{r['orig2']:.2f}**) · влияние **{r['impact']:.2f}** · "
            f"опережение **{lead_s}** · слава-волны **{wake_s}** · "
            f"новизна-vs-prior **{r['prior_nov']:.2f}** · frac_after **{r['frac_after']:.2f}** · "
            f"раннесть **{r['earliness']:.2f}** · "
            f"[arxiv:{r['arxiv_id']}](https://arxiv.org/abs/{r['arxiv_id']})</sub>")
    return "\n\n---\n\n".join(out)


EXAMPLES = [
    # free-text + class
    ["retrieval augmented generation", "", "EARTH-QUAKER", "все", "все", "релевантность (match)", 10],
    ["retrieval augmented generation", "", "FORGOTTEN-PIONEER", "все", "все", "релевантность (match)", 10],
    ["chain of thought reasoning", "", "EARTH-QUAKER", "все", "все", "релевантность (match)", 10],
    # pure geometry browse (no text) over a named topic
    ["", "", "EARTH-QUAKER", "transformers", "все", "слава волны (after_cit — как цитируют тех, кто пришёл ПОСЛЕ)", 12],
    ["", "", "EARTH-QUAKER", "diffusion_models", "все", "оригинаторность (after_density)", 12],
    ["", "", "все", "gans", "все", "опережение траектории (lead_years)", 12],
    ["", "", "FORGOTTEN-PIONEER", "graph_neural_networks", "все", "оригинаторность (after_density)", 12],
    ["", "", "все", "transformers", "все", "новизна vs prior work", 12],
    ["", "", "все", "reinforcement_learning", "все", "ранний в теме (n_before↓)", 12],
    # text + topic + geometric sort
    ["multimodal", "", "все", "diffusion_models", "все", "оригинаторность (after_density)", 12],
    ["graph", "", "FORGOTTEN-PIONEER", "graph_neural_networks", "все", "новизна vs prior work", 12],
]

DESC = ("Поиск по **всем ~442 000 статьям** arXiv (cs.CL/CV/LG/AI). У каждой статьи — метка **4-классовой "
        "схемы** (🌋 землетрясение · 🕯️ забытый пионер · 📈 популярно-производное · рядовое) и набор "
        "**геометрических осей** (все citation-free, кроме «влияния»). Можно: искать по тексту, фильтровать "
        "по **классу**, по одной из **10 тем** и по **области**, и **сортировать** по любой оси. "
        "*Оставьте текст пустым* — получите чистый просмотр темы по геометрии (напр. «самые оригинаторные "
        "забытые пионеры в diffusion_models»).")

HELP = """
### Оси (что значат)
- **оригинаторность** (`after_density`) — насколько плотно «волна» статей идёт ПОСЛЕ этой, в её смысловой
  окрестности. Высокая = многие пришли следом → она шла впереди. **Citation-free.**
- **опережение** (`lead_years`) — на сколько ЛЕТ статья опережает (+) или отстаёт (−) от траектории своей
  темы (проекция на скорость дрейфа кластера). **Citation-free.** *Экспериментальная, шумная ось — у самых
  «забегающих» статей сигнал нестабилен; полезна для просмотра, не для рейтинга.*
- **слава волны** (`after_cit`) — насколько цитируемы статьи, пришедшие ПОСЛЕ неё рядом по смыслу. Высокая =
  породила известную волну (сильный косвенный признак оригинатора). **Citation-free для самой статьи.**
- **влияние** — перцентиль собственных цитирований (within-year). *Единственная не-citation-free ось.*
- **новизна-vs-prior** (`prior_nov`) — насколько статья далека от того, что было ДО неё.
- **frac_after** — доля семантических соседей, опубликованных позже неё.
- **раннесть** — насколько мало статей в теме было до неё (рано зашла).

### 4 класса
🌋 **землетрясение** = оригинатор И сильно цитируется · 🕯️ **забытый пионер** = оригинатор, но цитирований
мало (**кандидат**, класс шумный по построению) · 📈 **популярно-производное** = цитируется, но
оригинаторность низкая · рядовое = остальное.

### Контролы
- **Include / Exclude** — темы свободным текстом (семантический матч; для этого нужен ключ OpenAI). Несколько
  include = AND. Exclude — вето.
- **Класс / Тема / Область** — фильтры. **Тема** — одна из 10 (diffusion_models, transformers, gans, …).
- **Сортировка** — по какой оси ранжировать. С пустым Include — это чистый просмотр по геометрии.
- **# результатов**.
"""

with gr.Blocks(title="4-class + geometry novelty search over all arXiv") as demo:
    gr.Markdown("# 🔭 Поиск новизны по всем ~442K статей arXiv — 4 класса · 10 тем · геометрия\n" + DESC)
    with gr.Accordion("❓  Что значат оси и контролы — гайд", open=False):
        gr.Markdown(HELP)
    with gr.Row():
        include = gr.Textbox(label="Include topics (через запятую; можно пусто)",
                             value="retrieval augmented generation", scale=3)
        exclude = gr.Textbox(label="Exclude topic (вето)", value="", scale=2)
    with gr.Row():
        only_class = gr.Dropdown(CLS_OPTS, value="EARTH-QUAKER", label="Класс")
        only_topic = gr.Dropdown(TOPIC_OPTS, value="все", label="Тема (10)")
        only_field = gr.Dropdown(FIELD_OPTS, value="все", label="Область")
    with gr.Row():
        sort_by = gr.Dropdown(SORT_OPTS, value=SORT_OPTS[0], label="Сортировка (геом. ось)")
        top = gr.Slider(5, 30, value=12, step=1, label="# результатов")
    btn = gr.Button("Search", variant="primary")
    out = gr.Markdown()
    btn.click(run_query, [include, exclude, only_class, only_topic, only_field, sort_by, top], out)
    gr.Examples(EXAMPLES, [include, exclude, only_class, only_topic, only_field, sort_by, top], out,
                run_query, cache_examples=False, label="Примеры (текст+класс, и чистый просмотр по геометрии)")

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7861, share=True)
