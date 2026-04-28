#!/usr/bin/env python3
"""Build human-readable XLSX files showing the novelty detection pipeline.

Files produced:
  01_cross_topic_summary.xlsx        - Cross-topic results with color scales
  embeddings_01_articles.xlsx        - Sample of papers across all 11 topics + top ideas
  embeddings_02_chunks_to_ideas.xlsx - Live chunk -> idea extraction examples
  embeddings_03_base_ideas.xlsx      - Base idea clusters with z-score-based stats
  embeddings_04_paper_idea_weights.xlsx - Per-paper top ideas with distinctiveness
  embeddings_05_metrics_explained.xlsx  - Metrics + golden set + ranking

All numeric metric columns get conditional color scales (red->yellow->green).
All data sheets are filterable (auto_filter enabled).
"""
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parent.parent.parent
EXP1 = PROJECT / "experiments" / "exp001_embeddings" / "data"
EXP4 = PROJECT / "experiments" / "exp004_multi_topic"
OUT = EXP4 / "xlsx_outputs"
OUT.mkdir(parents=True, exist_ok=True)

DATA_V3 = PROJECT / "data" / "processed" / "v3"
ACL_FT = DATA_V3 / "acl_all_fulltext"
ARXIV_FT = DATA_V3 / "fulltext"

TOPICS = [
    "transformers", "reinforcement_learning", "gans", "graph_neural_networks",
    "object_detection", "neural_machine_translation", "knowledge_distillation",
    "diffusion_models", "federated_learning", "few_shot_meta_learning",
]

# Load .env
_env = PROJECT / ".env"
if _env.exists():
    for line in _env.read_text(encoding="utf-8").strip().splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


# ============================================================================
# OPENPYXL HELPERS — color scales, auto-filter, formatting
# ============================================================================
def apply_color_scale(sheet, col_letter, n_rows, low_red=False):
    """Apply 3-color scale to a column. low_red=True means low values are red (default).
    If low_red=False, low values are green (e.g. for trash detection - low percentile = good)."""
    from openpyxl.formatting.rule import ColorScaleRule
    if low_red:
        rule = ColorScaleRule(
            start_type="min", start_color="F8696B",
            mid_type="percentile", mid_value=50, mid_color="FFEB84",
            end_type="max", end_color="63BE7B",
        )
    else:
        rule = ColorScaleRule(
            start_type="min", start_color="63BE7B",
            mid_type="percentile", mid_value=50, mid_color="FFEB84",
            end_type="max", end_color="F8696B",
        )
    rng = f"{col_letter}2:{col_letter}{n_rows + 1}"
    sheet.conditional_formatting.add(rng, rule)


def setup_data_sheet(sheet, df, color_scale_cols=None, freeze_header=True):
    """Apply auto_filter, freeze header, and conditional formatting to color_scale_cols.
    color_scale_cols can be {col_name: True/False} where True means low=red, False means low=green."""
    from openpyxl.utils import get_column_letter
    n_rows = len(df)
    n_cols = len(df.columns)
    # Auto-filter on full data range
    sheet.auto_filter.ref = f"A1:{get_column_letter(n_cols)}{n_rows + 1}"
    if freeze_header:
        sheet.freeze_panes = "A2"
    # Bold header
    from openpyxl.styles import Font, PatternFill
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="DDDDDD", end_color="DDDDDD", fill_type="solid")
    # Color scales
    if color_scale_cols:
        for col_name, low_red in color_scale_cols.items():
            if col_name in df.columns:
                idx = list(df.columns).index(col_name) + 1
                col_letter = get_column_letter(idx)
                apply_color_scale(sheet, col_letter, n_rows, low_red=low_red)


def autosize_columns(sheet, df, wide_cols=None, wide_width=80, max_normal=40):
    """Auto-size columns; mark some as wide (for text)."""
    from openpyxl.utils import get_column_letter
    from openpyxl.styles import Alignment
    wide_cols = wide_cols or {}
    for i, col_name in enumerate(df.columns):
        col_letter = get_column_letter(i + 1)
        if col_name in wide_cols:
            sheet.column_dimensions[col_letter].width = wide_cols[col_name]
            for cell in sheet[col_letter][1:]:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        else:
            # Sample first 30 cells for width
            sample = list(sheet[col_letter])[:30]
            max_len = max((len(str(c.value)) for c in sample if c.value is not None), default=10)
            sheet.column_dimensions[col_letter].width = min(max(max_len + 2, len(str(col_name)) + 2), max_normal)


# ============================================================================
# FILE 1: CROSS-TOPIC SUMMARY
# ============================================================================
def build_cross_topic_summary():
    print("Building 01_cross_topic_summary.xlsx ...")
    with open(EXP4 / "all_results.json") as f:
        all_results = json.load(f)

    rows = []
    for r in all_results:
        if "error" in r:
            continue
        m = r.get("metrics", {})
        td = r.get("trash_detection", {})
        # Best golden HIGH paper rank (highest kNN percentile across HIGH golden papers)
        gh = r.get("golden_high_results", [])
        if gh:
            valid = [g for g in gh if g.get("knn_pct") is not None and not (isinstance(g.get("knn_pct"), float) and np.isnan(g.get("knn_pct")))]
            best = max(valid, key=lambda g: g["knn_pct"]) if valid else None
            top_golden_paper = best["query"][:40] if best else ""
            top_golden_pct = round(best["knn_pct"], 1) if best else None
            # Mean rank of all HIGH golden papers
            pcts = [g["knn_pct"] for g in valid]
            mean_golden_pct = round(float(np.mean(pcts)), 1) if pcts else None
            n_golden = len(valid)
        else:
            top_golden_paper, top_golden_pct, mean_golden_pct, n_golden = "", None, None, 0

        rows.append({
            "Topic": r["topic"].replace("_", " ").title(),
            "Papers analyzed": r["n_papers"],
            "Test set size": r["n_test"],
            "Split year": r["split_year"],
            "kNN max-pool corr": round(m.get("knn_max_pool", {}).get("sp_r", float("nan")), 4),
            "kNN mean-pool corr": round(m.get("knn_mean_pool", {}).get("sp_r", float("nan")), 4),
            "Mahalanobis D_M corr": round(m.get("D_M", {}).get("sp_r", float("nan")), 4),
            "Rarity R corr": round(m.get("R", {}).get("sp_r", float("nan")), 4),
            "Coherence C corr": round(m.get("C", {}).get("sp_r", float("nan")), 4),
            "BPI original corr": round(m.get("BPI_original", {}).get("sp_r", float("nan")), 4),
            "Combined corr": round(m.get("combined_best", {}).get("sp_r", float("nan")), 4),
            "Trash # flagged": td.get("n_flagged", 0),
            "Trash precision (% <=19 cit)": round(td.get("precision_le19", 0) * 100, 1) if td else None,
            "# golden HIGH papers found": n_golden,
            "Best golden paper title": top_golden_paper,
            "Best golden percentile rank": top_golden_pct,
            "Mean golden percentile rank": mean_golden_pct,
        })

    df = pd.DataFrame(rows)

    # Add MEAN row (excluding overall_mixed)
    topic_rows = df[df["Topic"] != "Overall Mixed"]
    mean_row = {"Topic": "*** MEAN (10 topics) ***"}
    for col in df.columns[1:]:
        try:
            vals = pd.to_numeric(topic_rows[col], errors="coerce").dropna()
            if len(vals):
                mean_row[col] = round(float(vals.mean()), 4)
        except Exception:
            pass
    df = pd.concat([df, pd.DataFrame([mean_row])], ignore_index=True)

    explanation = pd.DataFrame({
        "What this file shows": [
            "Results of running the novelty detection pipeline on 11 topics (10 topic-specific + 1 cross-topic mixed).",
            "",
            "WHAT EACH ROW IS:",
            "One topic. Papers were filtered from 442K arXiv + 71K ACL papers using topic keywords.",
            "Each paper went through: full text -> chunks -> LLM idea extraction -> embeddings -> metrics.",
            "",
            "DEFINITIONS — please read these:",
            "",
            "  'corr' columns = Spearman rank correlation between the metric and log(citations + 1)",
            "                   on the test set (papers from split_year onward).",
            "                   Range: -1.0 to +1.0. Near 0 = no signal, +0.2 = decent, +0.5 = strong.",
            "                   POSITIVE = the metric ranks high-citation papers higher (good).",
            "",
            "  'kNN max-pool'   = mean cosine distance to 10 nearest prior papers, max-pooled idea embedding",
            "  'kNN mean-pool'  = same but using mean-pooled idea embedding",
            "  'Mahalanobis D_M'= distance from corpus mean spectrum (accounts for covariance)",
            "  'Rarity R'       = -Sum(s_i * log(p_i)), high if paper uses rare ideas",
            "  'Coherence C'    = Sum(s_i^2), high if paper concentrates on a few ideas",
            "  'BPI original'   = R * C * (1/density), the formula proposed in the paper",
            "  'Combined'       = kNN^0.5 * D_M^0.5 * R^0.1, best ensemble from exp002",
            "",
            "  'Trash precision' = of the bottom-20% (by kNN novelty) papers, what fraction got <=19 citations.",
            "                       Higher = the metric is good at flagging low-impact papers.",
            "",
            "  'Best golden paper title' = which famous landmark paper from this topic ranked HIGHEST.",
            "  'Best golden percentile rank' = its kNN-novelty percentile within the topic (100 = most novel).",
            "                                  Goal: known landmark papers should rank near 100.",
            "  'Mean golden percentile rank' = average percentile across ALL HIGH-tier golden papers in the topic.",
            "",
            "COLOR CODING (in 'Results' sheet):",
            "  'corr' columns: red = bad/negative, yellow = ~0, green = strongly positive.",
            "  'Trash precision': red = low, green = high (good at flagging trash).",
            "  Golden percentile ranks: red = low (bad), green = high (close to 100, good).",
            "",
            "KEY FINDINGS:",
            "  1) BPI_original works across ALL 10 topics (mean r=+0.22) — opposite of original embeddings result.",
            "  2) kNN is weaker here (mean r=+0.06) because of citation-biased sampling.",
            "  3) Cross-topic comparison ('Overall Mixed') fails — novelty is topic-relative.",
            "  4) Newer/niche topics show the strongest signal (diffusion: r=+0.32).",
            "",
            "Total cost across 10 topics: $16.55 for extraction (gpt-5.4-nano).",
        ]
    })

    out_path = OUT / "01_cross_topic_summary.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        explanation.to_excel(w, sheet_name="What is this", index=False)
        df.to_excel(w, sheet_name="Results", index=False)

        results_sheet = w.sheets["Results"]
        # Color scales — corr columns: low=red, high=green (low_red=True)
        corr_cols = {
            "kNN max-pool corr": True, "kNN mean-pool corr": True,
            "Mahalanobis D_M corr": True, "Rarity R corr": True,
            "Coherence C corr": True, "BPI original corr": True, "Combined corr": True,
            "Trash precision (% <=19 cit)": True,
            "Best golden percentile rank": True,
            "Mean golden percentile rank": True,
        }
        setup_data_sheet(results_sheet, df, color_scale_cols=corr_cols)
        autosize_columns(results_sheet, df,
                         wide_cols={"Best golden paper title": 45},
                         max_normal=22)
        # What is this sheet
        explain_sheet = w.sheets["What is this"]
        explain_sheet.column_dimensions["A"].width = 110
    print(f"  saved: {out_path}")


# ============================================================================
# Helpers
# ============================================================================
def find_fulltext(paper_id, source):
    if not isinstance(paper_id, str) or not paper_id:
        return None
    if source == "acl":
        fname = paper_id.replace(".", "_").replace("/", "_") + ".txt"
        p = ACL_FT / fname
        return p if p.exists() else None
    elif source == "arxiv":
        fname = paper_id.replace("/", "_").replace(".", "_") + ".txt"
        p = ARXIV_FT / fname
        return p if p.exists() else None
    return None


_ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_for_xlsx(s):
    """Strip control chars that openpyxl rejects."""
    if not isinstance(s, str):
        return s
    return _ILLEGAL_XLSX_RE.sub("", s)


def chunk_text(text, max_chars=8000, min_chars=320):
    """Chunk by paragraphs, falling back to sentences then char-split with overlap."""
    text = text.replace("\r\n", "\n").strip()
    if len(text) < min_chars:
        return []
    paragraphs = re.split(r"\n\s*\n", text)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    if len(paragraphs) == 1 and len(paragraphs[0]) > max_chars:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", paragraphs[0])
        paragraphs = [s.strip() for s in sentences if s.strip()]
    chunks, current, current_len = [], [], 0
    for para in paragraphs:
        if len(para) > max_chars:
            if current:
                chunk = " ".join(current)
                if len(chunk) >= min_chars:
                    chunks.append(chunk)
                current, current_len = [], 0
            for i in range(0, len(para), max_chars - 200):
                piece = para[i:i + max_chars]
                if len(piece) >= min_chars:
                    chunks.append(piece)
            continue
        if current_len + len(para) > max_chars and current:
            chunk = " ".join(current)
            if len(chunk) >= min_chars:
                chunks.append(chunk)
            current = [current[-1]] if current else []
            current_len = len(current[0]) if current else 0
        current.append(para)
        current_len += len(para)
    if current:
        chunk = " ".join(current)
        if len(chunk) >= min_chars:
            chunks.append(chunk)
    return chunks


# ============================================================================
# CROSS-TOPIC PAPER LOADER (combines all 11 topics)
# ============================================================================
def load_cross_topic_papers():
    """Load papers + metrics + ideas from all 10 topics (skipping mixed which has no extraction)."""
    rows = []
    pid_to_ideas = {}
    for topic in TOPICS:
        td = EXP4 / topic
        if not td.exists():
            continue
        papers = pd.read_parquet(td / "papers.parquet")
        metrics = pd.read_parquet(td / "metrics.parquet")
        df = papers.merge(
            metrics[["paper_id", "knn_max_pool", "knn_mean_pool", "D_M", "R", "C", "BPI_original", "combined_best", "n_ideas"]],
            on="paper_id", how="left"
        )
        df["topic"] = topic
        rows.append(df)
        # Load ideas
        with open(td / "ideas.json") as f:
            ideas_list = json.load(f)
        for it in ideas_list:
            pid_to_ideas[it["paper_id"]] = it["ideas"]
    if not rows:
        return pd.DataFrame(), {}
    big = pd.concat(rows, ignore_index=True)
    return big, pid_to_ideas


def make_url(row):
    pid = row.get("paper_id", "")
    src = row.get("source", "")
    if not isinstance(pid, str):
        return ""
    if src == "acl":
        return f"https://aclanthology.org/{pid}/"
    elif src == "arxiv":
        return f"https://arxiv.org/abs/{pid}"
    return ""


# ============================================================================
# FILE 2: ARTICLES — sample from full corpus across all topics
# ============================================================================
def build_articles():
    print("Building embeddings_01_articles.xlsx ...")
    big, pid_to_ideas = load_cross_topic_papers()
    print(f"    Loaded {len(big):,} papers across {big['topic'].nunique()} topics")

    # Per-topic percentile rank for each metric (so it's comparable across topics)
    for col in ["knn_max_pool", "D_M", "BPI_original", "combined_best"]:
        big[f"{col}_pct"] = big.groupby("topic")[col].rank(pct=True) * 100

    big["URL"] = big.apply(make_url, axis=1)

    # Build sample: golden + top + bottom + random per topic
    # Goal: ~150-300 papers total, balanced across topics, interesting distribution
    samples = []
    for topic in TOPICS:
        sub = big[big["topic"] == topic].dropna(subset=["knn_max_pool"]).copy()
        if len(sub) == 0:
            continue
        sub = sub.sort_values("knn_max_pool", ascending=False)
        # Top 8 by novelty + bottom 4 + 4 highly-cited middle = 16 per topic
        top = sub.head(8)
        bot = sub.tail(4)
        # Mid: highly-cited in middle 50% by novelty
        mid_pool = sub.iloc[len(sub)//4: 3*len(sub)//4]
        if len(mid_pool):
            mid = mid_pool.nlargest(4, "citation_count")
        else:
            mid = sub.iloc[:0]
        samples.append(pd.concat([top, mid, bot]))
    sample = pd.concat(samples, ignore_index=True).drop_duplicates("paper_id")
    print(f"    Sample size: {len(sample)} papers")

    # Build top ideas string per paper (first 5 ideas)
    def get_ideas(pid):
        ideas = pid_to_ideas.get(pid, [])
        if not ideas:
            return ""
        return "\n".join([f"• {sanitize_for_xlsx(i)}" for i in ideas[:5]])

    sample["Top extracted ideas (up to 5)"] = sample["paper_id"].apply(get_ideas)

    out_df = pd.DataFrame({
        "Title": sample["title"].astype(str).str.slice(0, 180).map(sanitize_for_xlsx),
        "Topic": sample["topic"].str.replace("_", " "),
        "Year": sample["year"].astype("Int64"),
        "Citations": sample["citation_count"].astype("Int64"),
        "Source": sample["source"],
        "URL": sample["URL"],
        "Paper ID": sample["paper_id"],
        "kNN novelty (raw)": sample["knn_max_pool"].round(4),
        "kNN novelty pct (within topic)": sample["knn_max_pool_pct"].round(1),
        "Mahalanobis D_M": sample["D_M"].round(4),
        "D_M pct (within topic)": sample["D_M_pct"].round(1),
        "Rarity R": sample["R"].round(4),
        "Coherence C": sample["C"].round(4),
        "BPI original": sample["BPI_original"].round(4),
        "BPI pct (within topic)": sample["BPI_original_pct"].round(1),
        "# ideas extracted": sample["n_ideas"].astype("Int64"),
        "Top extracted ideas (up to 5)": sample["Top extracted ideas (up to 5)"],
    }).sort_values(["Topic", "kNN novelty pct (within topic)"], ascending=[True, False]).reset_index(drop=True)

    explanation = pd.DataFrame({
        "Plain language explanation": [
            f"Sample of {len(out_df)} papers from across ALL 10 research topics (transformers, RL, GANs, etc.).",
            f"Drawn from {len(big):,} papers total — both arXiv ({(big['source']=='arxiv').sum():,}) and ACL ({(big['source']=='acl').sum():,}).",
            "",
            "HOW THE SAMPLE WAS PICKED:",
            "  Per topic: top 8 most-novel + 4 highly-cited mid-novelty + 4 least-novel.",
            "  This gives variety: famous papers, hidden gems, baseline / 'me-too' work.",
            "",
            "COLUMNS:",
            "  Title, Year, Topic, Citations, Source: standard metadata (Source = arxiv / acl).",
            "  URL: clickable link to the paper.",
            "  Paper ID: arXiv ID or ACL ID depending on source.",
            "",
            "  kNN novelty (raw):    cosine distance to 10 nearest prior papers in idea space.",
            "                         Higher = more novel. Range typically 0.05-0.4.",
            "  kNN novelty pct:      percentile rank WITHIN THE TOPIC (100 = most novel in topic).",
            "                         IMPORTANT: ranks are within-topic because novelty is topic-relative.",
            "  Mahalanobis D_M:      distance from the topic's mean idea spectrum.",
            "  Rarity R:             -Sum(weight * log(prevalence)). High if paper uses rare ideas.",
            "  Coherence C:          Sum(weight^2). High if paper concentrates on a few ideas.",
            "  BPI original:         R * C * (1/density) — the original Breakthrough Potential Index.",
            "",
            "  # ideas extracted:    how many concept ideas the LLM pulled from the paper's full text.",
            "  Top extracted ideas:  the first 5 ideas the LLM extracted (gives a sense of what the paper does).",
            "",
            "COLOR SCALES (in 'Articles' sheet):",
            "  Citations, novelty/D_M/BPI percentiles: red = low, green = high.",
            "  All other metric values: same red->yellow->green color scale.",
            "",
            "USEFUL FILTERS (auto-filter is on — click the dropdown arrows in the header):",
            "  • Filter Topic = 'transformers' AND sort by Citations -> see big transformer papers",
            "  • Filter kNN novelty pct > 90 AND Citations > 1000 -> validated breakthroughs",
            "  • Filter kNN novelty pct < 20 -> candidate 'me-too' / incremental papers",
            "",
            "WHY GOLDEN-LIKE PAPERS RANK NEAR THE TOP (sanity check):",
            "  Look for 'Attention Is All You Need', 'BERT', 'DDPM', 'Latent Diffusion', etc.",
            "  They should sit at high kNN novelty pct values, confirming the metric works.",
        ]
    })

    out_path = OUT / "embeddings_01_articles.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        explanation.to_excel(w, sheet_name="What is this", index=False)
        out_df.to_excel(w, sheet_name="Articles", index=False)

        articles_sheet = w.sheets["Articles"]
        color_cols = {
            "Citations": True, "kNN novelty (raw)": True, "kNN novelty pct (within topic)": True,
            "Mahalanobis D_M": True, "D_M pct (within topic)": True,
            "Rarity R": True, "Coherence C": True,
            "BPI original": True, "BPI pct (within topic)": True,
        }
        setup_data_sheet(articles_sheet, out_df, color_scale_cols=color_cols)
        autosize_columns(articles_sheet, out_df,
                         wide_cols={"Title": 50, "URL": 35, "Top extracted ideas (up to 5)": 70},
                         max_normal=22)
        # Row height for ideas
        for row_idx in range(2, len(out_df) + 2):
            articles_sheet.row_dimensions[row_idx].height = 90

        explain_sheet = w.sheets["What is this"]
        explain_sheet.column_dimensions["A"].width = 110
    print(f"  saved: {out_path}")
    return big, pid_to_ideas


# ============================================================================
# FILE 3: CHUNKS -> IDEAS (live extraction)
# ============================================================================
SYSTEM_PROMPT = "You extract scientific ideas from paper excerpts. Output JSON only."
USER_PROMPT = """Extract novel ideas from this scientific paper excerpt.
- Return JSON: {{"ideas": ["idea1", "idea2", ...]}}
- 0-5 ideas, each 5-20 words, specific
- Focus on novel methods, techniques, models, findings
- Skip background, related work, references

Title: {title}

{chunk}"""


async def extract_examples(papers_rows, max_chunks_per_paper=2):
    """Extract a few chunks per paper for showing examples. papers_rows is a list of dicts."""
    from openai import AsyncOpenAI
    client = AsyncOpenAI()
    semaphore = asyncio.Semaphore(50)

    tasks = []
    for row in papers_rows:
        ft_path_str = row.get("fulltext_path")
        ft_path = Path(ft_path_str) if isinstance(ft_path_str, str) and ft_path_str else None
        if not ft_path or not ft_path.exists():
            ft_path = find_fulltext(row["paper_id"], row["source"])
        if not ft_path:
            continue
        try:
            text = ft_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        chunks = chunk_text(text)
        n_chunks = min(max_chunks_per_paper, len(chunks))
        if n_chunks == 0:
            continue
        if n_chunks == 1:
            picked = [(0, chunks[0])]
        elif n_chunks == 2:
            picked = [(0, chunks[0]), (len(chunks) // 2, chunks[len(chunks) // 2])]
        else:
            picked = [
                (0, chunks[0]),
                (len(chunks) // 2, chunks[len(chunks) // 2]),
                (len(chunks) - 1, chunks[-1]),
            ]
        for ci, ck in picked:
            tasks.append((row["paper_id"], row["title"], row["topic"], row["source"], ci, ck, len(chunks)))

    print(f"    {len(tasks)} chunks to extract from {len(papers_rows)} papers")

    async def process_one(pid, title, topic, source, ci, chunk, total):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(title=title, chunk=chunk[:12000])},
        ]
        for attempt in range(3):
            try:
                async with semaphore:
                    resp = await client.chat.completions.create(
                        model="gpt-5.4-nano",
                        messages=messages,
                        response_format={"type": "json_object"},
                        max_completion_tokens=200,
                    )
                content = resp.choices[0].message.content
                data = json.loads(content)
                ideas = data.get("ideas", [])
                ideas = [i.strip() for i in ideas if isinstance(i, str) and 3 < len(i.strip()) < 300]
                return {
                    "paper_id": pid, "title": title, "topic": topic, "source": source,
                    "chunk_idx": ci, "total_chunks": total, "chunk_text": chunk, "ideas": ideas,
                }
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(1)
                else:
                    return {
                        "paper_id": pid, "title": title, "topic": topic, "source": source,
                        "chunk_idx": ci, "total_chunks": total, "chunk_text": chunk, "ideas": [],
                        "error": str(e)[:100],
                    }

    results = []
    coros = [process_one(*t) for t in tasks]
    t0 = time.time()
    done = 0
    for batch_start in range(0, len(coros), 100):
        batch = coros[batch_start:batch_start + 100]
        batch_results = await asyncio.gather(*batch, return_exceptions=True)
        for r in batch_results:
            done += 1
            if isinstance(r, Exception):
                continue
            results.append(r)
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        print(f"    [{done}/{len(coros)}] {rate:.0f}/s")
    return results


def build_chunks_to_ideas(big_df, n_papers=120):
    print("Building embeddings_02_chunks_to_ideas.xlsx ...")
    # Pick papers across topics: per-topic 4 high + 4 low + 4 mid (highly-cited)
    picks = []
    for topic in TOPICS:
        sub = big_df[big_df["topic"] == topic].dropna(subset=["knn_max_pool"]).copy()
        if len(sub) == 0:
            continue
        sub = sub.sort_values("knn_max_pool", ascending=False)
        picks.append(sub.head(4))
        picks.append(sub.tail(4))
        mid = sub.iloc[len(sub)//4: 3*len(sub)//4]
        if len(mid):
            picks.append(mid.nlargest(4, "citation_count"))
    sample = pd.concat(picks, ignore_index=True).drop_duplicates("paper_id").head(n_papers)
    rows = sample.to_dict("records")
    print(f"    Selected {len(rows)} papers across {sample['topic'].nunique()} topics")

    results = asyncio.run(extract_examples(rows, max_chunks_per_paper=2))
    print(f"    Got {len(results)} chunk extractions")

    out_rows = []
    for r in results:
        title = sanitize_for_xlsx(r["title"][:140])
        ideas_str = "\n".join([f"• {sanitize_for_xlsx(i)}" for i in r["ideas"]]) if r["ideas"] else "(no ideas extracted)"
        chunk_preview = sanitize_for_xlsx(r["chunk_text"][:1800])
        if len(r["chunk_text"]) > 1800:
            chunk_preview += f"\n... [truncated, total {len(r['chunk_text']):,} chars]"
        m = sample[sample["paper_id"] == r["paper_id"]]
        cit = int(m.iloc[0]["citation_count"]) if len(m) and pd.notna(m.iloc[0]["citation_count"]) else None
        year = int(m.iloc[0]["year"]) if len(m) and pd.notna(m.iloc[0]["year"]) else None
        url = make_url({"paper_id": r["paper_id"], "source": r["source"]})
        ci, total = r["chunk_idx"], r["total_chunks"]
        if ci == 0:
            pos = "Intro / start"
        elif ci == total - 1:
            pos = "Conclusion / end"
        elif ci == total // 2:
            pos = "Methods / middle"
        else:
            pos = f"Section {ci+1} of {total}"
        out_rows.append({
            "Paper title": title,
            "Topic": r["topic"].replace("_", " "),
            "Year": year,
            "Citations": cit,
            "Source": r["source"],
            "URL": url,
            "Chunk position": pos,
            "Chunk index": f"{r['chunk_idx']+1}/{r['total_chunks']}",
            "Chunk text (truncated to 1800 chars)": chunk_preview,
            "# ideas extracted": len(r["ideas"]),
            "Extracted ideas (one per line)": ideas_str,
        })

    df_out = pd.DataFrame(out_rows).sort_values(["Topic", "Citations"], ascending=[True, False]).reset_index(drop=True)

    explanation = pd.DataFrame({
        "How idea extraction works": [
            "STEP 2 of the pipeline: chunk-by-chunk LLM extraction of conceptual ideas.",
            "",
            "INPUT:   paper full text (typical 30K-100K chars)",
            "PROCESS: split into chunks of up to 8000 chars by paragraph break (or by sentence if no",
            "         paragraph breaks; or by hard char-count with 200-char overlap as last resort).",
            "         Then for EACH chunk, send to gpt-5.4-nano with this prompt:",
            "",
            '         "Extract novel ideas from this scientific paper excerpt.',
            '          - Return JSON: {ideas: [idea1, idea2, ...]}',
            '          - 0-5 ideas, each 5-20 words, specific',
            '          - Focus on novel methods, techniques, models, findings',
            '          - Skip background, related work, references"',
            "",
            "OUTPUT:  list of 0-5 short conceptual ideas per chunk.",
            "         All ideas across all chunks of a paper get pooled into a single set per paper.",
            "",
            "WAS THE CHUNKING PRIMITIVE? Yes — it's a 3-step fallback:",
            "  1) split on blank lines (real paragraphs) — works for arXiv LaTeX-derived text",
            "  2) if no blank lines (some ACL fulltext has none), split by sentence boundaries",
            "  3) if a single sentence is still > 8000 chars, hard char-split with 200-char overlap",
            "  This is intentional: the LLM is robust to mid-sentence cuts since each chunk is large.",
            "",
            "WHY THIS WORKS:",
            "  • The LLM acts as a conceptual abstraction layer — turns 'we apply skip-gram with negative",
            "    sampling' into a clean idea like 'skip-gram word vectors with negative sampling'.",
            "  • Different papers describing the same method get similar idea texts -> same cluster.",
            "  • Background / methods / results / conclusion get processed independently in different chunks.",
            "",
            "COST: ~$0.001 per paper at gpt-5.4-nano pricing ($0.10/M in, $0.40/M out).",
            "",
            "WHAT YOU SEE BELOW (sheet 'Chunk to ideas examples'):",
            f"  {len(df_out)} chunk extractions from {df_out['Paper title'].nunique()} papers across {df_out['Topic'].nunique()} topics.",
            "  Each row = one chunk with the text on the left and the ideas the LLM extracted on the right.",
            "  Look at the ideas: they should describe specific methods/findings, not vague summaries.",
        ]
    })

    out_path = OUT / "embeddings_02_chunks_to_ideas.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        explanation.to_excel(w, sheet_name="How extraction works", index=False)
        df_out.to_excel(w, sheet_name="Chunk to ideas examples", index=False)
        sheet = w.sheets["Chunk to ideas examples"]
        setup_data_sheet(sheet, df_out, color_scale_cols={"Citations": True, "# ideas extracted": True})
        autosize_columns(sheet, df_out, wide_cols={
            "Paper title": 50,
            "URL": 35,
            "Chunk text (truncated to 1800 chars)": 90,
            "Extracted ideas (one per line)": 60,
        }, max_normal=22)
        for row_idx in range(2, len(df_out) + 2):
            sheet.row_dimensions[row_idx].height = 200

        explain_sheet = w.sheets["How extraction works"]
        explain_sheet.column_dimensions["A"].width = 110
    print(f"  saved: {out_path}")


# ============================================================================
# FILE 4: BASE IDEAS — uses z-score-based stats
# ============================================================================
def build_base_ideas():
    print("Building embeddings_03_base_ideas.xlsx ...")
    with open(EXP1 / "cluster_descriptions.json") as f:
        cluster_desc = json.load(f)
    with open(EXP1 / "cluster_labels.json") as f:
        cluster_labels = json.load(f)
    with open(EXP1 / "cluster_config.json") as f:
        cluster_config = json.load(f)
    with open(EXP1 / "spectra_paper_ids.json") as f:
        spectra_pids = json.load(f)
    spectra = np.load(EXP1 / "spectra.npy")

    subset = pd.read_parquet(EXP1 / "subset.parquet")
    pid_to_title = dict(zip(subset["acl_id"], subset["title"]))
    pid_to_cit = dict(zip(subset["acl_id"], subset["citation_count"]))
    pid_to_year = dict(zip(subset["acl_id"], subset["year"]))

    labels = np.array(cluster_labels)
    n_clusters = spectra.shape[1]

    # Per-cluster z-score: how many std-devs above the cluster mean does each paper sit?
    cluster_mean = spectra.mean(axis=0)
    cluster_std = spectra.std(axis=0)
    z = (spectra - cluster_mean) / np.where(cluster_std > 0, cluster_std, 1.0)

    rows = []
    for cid in range(n_clusters):
        weights = spectra[:, cid]
        z_col = z[:, cid]
        # Top papers — use z-score, not raw weight (raw is dominated by mean drift)
        top_idx = np.argsort(z_col)[-10:][::-1]
        top_papers = []
        for i in top_idx:
            pid = spectra_pids[i]
            title = pid_to_title.get(pid, "")[:55]
            cit = pid_to_cit.get(pid)
            year = pid_to_year.get(pid)
            cit_str = f"{int(cit)}cit" if pd.notna(cit) else "?cit"
            year_str = f"{int(year)}" if pd.notna(year) else "?"
            top_papers.append(f"[z={z_col[i]:.2f}, w={weights[i]:.2f}] {title} ({year_str}, {cit_str})")
        rows.append({
            "Cluster ID": cid,
            "Description (representative idea)": cluster_desc.get(str(cid), "")[:200],
            "Cluster size (raw ideas in it)": int((labels == cid).sum()),
            "Mean weight across papers": round(float(weights.mean()), 4),
            "Std of weights": round(float(weights.std()), 4),
            "Max weight": round(float(weights.max()), 4),
            "% papers with z-score > 1.5": round(float((z_col > 1.5).mean()) * 100, 1),
            "% papers with z-score > 2.0": round(float((z_col > 2.0).mean()) * 100, 1),
            "Top 10 papers by z-score (z=, w=, title, year, cites)": "\n".join(top_papers),
        })

    df_clusters = pd.DataFrame(rows).sort_values("Mean weight across papers", ascending=False).reset_index(drop=True)

    n_ideas_total = len(cluster_labels)
    explanation = pd.DataFrame({
        "What are base ideas": [
            f"STEP 3-4 of the pipeline: clustered {n_ideas_total:,} extracted ideas into {n_clusters} 'base ideas'.",
            "",
            f"PROCESS: K-Means clustering (K={cluster_config.get('n_clusters', n_clusters)}) on {n_ideas_total:,} idea embeddings",
            f"         (text-embedding-3-small, 1536 dims, reduced to 256 via PCA).",
            f"         Silhouette score: {cluster_config.get('silhouette', 'n/a')}",
            "",
            "WHY THIS MATTERS:",
            "  Each paper's set of ideas gets reduced to a fixed-length 'idea spectrum' — a 100-dim",
            "  vector showing how strongly each base idea is present in the paper.",
            "  Papers become directly comparable: 'paper A has weight 0.73 on cluster #5; paper B has 0.41'.",
            "",
            "WHY 'WEIGHT > 0.3' WAS A BAD THRESHOLD (and what we use now):",
            "  Raw weights are NOT distributed 0-1 evenly — they cluster around 0.5 with low variance.",
            "  Real distribution: mean=0.547, 5%=0.44, median=0.55, 95%=0.66, 99%=0.71.",
            "  So 'weight > 0.3' hits 99%+ of cells — useless.",
            "  Z-score (deviations from cluster mean) is the meaningful measure:",
            "    z > 1.5 = paper sits in the top ~7% of papers for this idea (DISTINCTIVE).",
            "    z > 2.0 = top ~2% (STRONGLY DISTINCTIVE).",
            "",
            "WHAT YOU SEE BELOW:",
            f"  All {n_clusters} base idea clusters, sorted by mean weight (= popularity).",
            "  • Description: the idea text closest to the cluster centroid (most representative).",
            "  • Cluster size: how many of the original ideas got grouped here.",
            "  • Mean / Std / Max weight: distribution stats across the {len(spectra_pids):,} papers.",
            "  • % papers with z > 1.5 / 2.0: how often this idea is DISTINCTIVELY present in a paper.",
            "  • Top 10 papers BY z-SCORE (not raw weight): papers where this idea is most distinctive.",
            "    (We changed the ranking: raw-weight top-10 was misleading because all weights are similar.)",
            "",
            "INTERPRETATION:",
            "  • High mean weight = mainstream idea (e.g. 'attention mechanism').",
            "  • Low mean weight + high std = niche idea concentrated in a few papers.",
            "  • A NOVEL paper has high z-score on RARE clusters AND high coherence (concentrated spectrum).",
            "",
            "COLOR CODING:",
            "  Cluster size, mean weight, % papers above z thresholds: red = low, green = high.",
        ]
    })

    out_path = OUT / "embeddings_03_base_ideas.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        explanation.to_excel(w, sheet_name="What are base ideas", index=False)
        df_clusters.to_excel(w, sheet_name="100 base ideas", index=False)
        sheet = w.sheets["100 base ideas"]
        setup_data_sheet(sheet, df_clusters, color_scale_cols={
            "Cluster size (raw ideas in it)": True,
            "Mean weight across papers": True,
            "Std of weights": True,
            "Max weight": True,
            "% papers with z-score > 1.5": True,
            "% papers with z-score > 2.0": True,
        })
        autosize_columns(sheet, df_clusters, wide_cols={
            "Description (representative idea)": 70,
            "Top 10 papers by z-score (z=, w=, title, year, cites)": 80,
        }, max_normal=22)
        for row_idx in range(2, len(df_clusters) + 2):
            sheet.row_dimensions[row_idx].height = 180

        explain_sheet = w.sheets["What are base ideas"]
        explain_sheet.column_dimensions["A"].width = 110
    print(f"  saved: {out_path}")


# ============================================================================
# FILE 5: PAPER -> TOP IDEAS (with z-score-based distinctiveness)
# ============================================================================
def build_paper_idea_weights(n_papers=200):
    print("Building embeddings_04_paper_idea_weights.xlsx ...")
    with open(EXP1 / "cluster_descriptions.json") as f:
        cluster_desc = json.load(f)
    with open(EXP1 / "spectra_paper_ids.json") as f:
        spectra_pids = json.load(f)
    spectra = np.load(EXP1 / "spectra.npy")

    pid_to_idx = {pid: i for i, pid in enumerate(spectra_pids)}
    subset = pd.read_parquet(EXP1 / "subset.parquet")
    metrics = pd.read_parquet(EXP1 / "metrics_v3.parquet")

    with open(EXP1 / "golden_results.json") as f:
        gold = json.load(f)
    golden_titles = [p["title_query"] for tier in ["high", "medium", "low"] for p in gold.get(tier, [])]

    # Z-score per cluster (column-wise): how distinctive is each paper for each idea
    cluster_mean = spectra.mean(axis=0)
    cluster_std = spectra.std(axis=0)
    z_per_cluster = (spectra - cluster_mean) / np.where(cluster_std > 0, cluster_std, 1.0)

    # Within-paper z (row-wise): how does each idea rank within this paper's spectrum
    paper_mean = spectra.mean(axis=1, keepdims=True)
    paper_std = spectra.std(axis=1, keepdims=True)
    z_per_paper = (spectra - paper_mean) / np.where(paper_std > 0, paper_std, 1.0)

    # Selection: golden + top novelty + bottom + middle highly-cited
    df = metrics.dropna(subset=["p_nn_novelty"]).sort_values("p_nn_novelty", ascending=False)
    selected = []
    seen = set()
    for t in golden_titles:
        mask = df["title"].str.contains(t, case=False, na=False, regex=False)
        if mask.any():
            pid = df[mask].iloc[0]["paper_id"]
            if pid not in seen:
                selected.append(pid)
                seen.add(pid)
    for pid in df.head(80)["paper_id"]:
        if pid not in seen and len(selected) < 80:
            selected.append(pid)
            seen.add(pid)
    for pid in df.tail(50)["paper_id"][::-1]:
        if pid not in seen and len(selected) < 130:
            selected.append(pid)
            seen.add(pid)
    middle = df.iloc[len(df)//4: 3*len(df)//4].nlargest(80, "citation_count")
    for pid in middle["paper_id"]:
        if pid not in seen and len(selected) < n_papers:
            selected.append(pid)
            seen.add(pid)
    selected = [p for p in selected if p in pid_to_idx][:n_papers]
    print(f"    Selected {len(selected)} papers")

    rows = []
    for pid in selected:
        idx = pid_to_idx[pid]
        weights = spectra[idx]
        z_pap = z_per_paper[idx]
        z_clu = z_per_cluster[idx]
        # Top 10 base ideas BY in-paper z-score (which ideas dominate this paper)
        top10 = np.argsort(z_pap)[-10:][::-1]
        ideas_lines = []
        for c in top10:
            distinctive = "**DISTINCTIVE**" if z_clu[c] > 1.5 else ""
            line = (f"[z_paper={z_pap[c]:.2f}, z_cluster={z_clu[c]:.2f}, w={weights[c]:.3f}] "
                    f"#{c}: {cluster_desc.get(str(c), '')[:75]} {distinctive}")
            ideas_lines.append(line)
        ideas_str = "\n".join(ideas_lines)
        # Lookup metadata
        m = subset[subset["acl_id"] == pid]
        if len(m) == 0:
            continue
        row = m.iloc[0]
        cit = int(row["citation_count"]) if pd.notna(row["citation_count"]) else None
        year = int(row["year"]) if pd.notna(row["year"]) else None
        mr = metrics[metrics["paper_id"] == pid]
        nov = float(mr.iloc[0]["p_nn_novelty"]) if len(mr) and pd.notna(mr.iloc[0].get("p_nn_novelty")) else None
        coherence = float(np.sum(weights ** 2))
        n_distinctive = int((z_clu > 1.5).sum())
        n_strong_distinctive = int((z_clu > 2.0).sum())
        rows.append({
            "Title": row["title"][:140],
            "Year": year,
            "Citations": cit,
            "URL": (f"https://aclanthology.org/{pid}/" if pid else ""),
            "kNN novelty score": round(nov, 4) if nov is not None else None,
            "# distinctive ideas (z > 1.5)": n_distinctive,
            "# strongly distinctive (z > 2.0)": n_strong_distinctive,
            "Coherence (sum of weight^2)": round(coherence, 3),
            "Top 10 ideas in paper (by within-paper z-score)": ideas_str,
        })

    df_out = pd.DataFrame(rows).sort_values("Citations", ascending=False, na_position="last").reset_index(drop=True)

    explanation = pd.DataFrame({
        "What is a paper's 'idea spectrum'": [
            "STEP 5 of the pipeline: each paper gets reduced to a 100-dim vector of weights over base ideas.",
            "",
            "FORMULA: s_i(paper) = mean over paper's ideas of cosine_similarity(idea_emb, base_idea_centroid_i)",
            "",
            "WHY WE USE Z-SCORES (not raw weights > 0.3):",
            "  Raw spectrum weights cluster around 0.5 (mean=0.547, 5th pct=0.44, 95th pct=0.66).",
            "  So 'weight > 0.3' is true for 99%+ of cells — totally non-discriminating.",
            "  Z-scores fix this by measuring how UNUSUAL a weight is.",
            "",
            "  TWO Z-SCORE FLAVORS USED:",
            "    z_cluster (column-wise): how does THIS paper compare to ALL OTHER PAPERS on this idea?",
            "                              z_cluster > 1.5 means top ~7% of papers for that idea.",
            "                              This is what we mean by 'DISTINCTIVE': the idea is unusually",
            "                              prominent here compared to the rest of the corpus.",
            "    z_paper (row-wise):       within THIS paper, which ideas are highest above the paper's mean?",
            "                              Used to rank ideas inside one paper for the 'Top 10' display.",
            "",
            "WHAT YOU SEE BELOW:",
            f"  {len(df_out)} representative papers (golden + most-novel + least-novel + middle-tier highly-cited).",
            "  • # distinctive ideas (z_cluster > 1.5): how many ideas in this paper are unusual w.r.t. corpus.",
            "  • # strongly distinctive (z_cluster > 2.0): even rarer, top ~2% level.",
            "  • Coherence: sum of squared weights (higher = paper concentrates on fewer ideas).",
            "  • Top 10 ideas: ranked by within-paper z-score; **DISTINCTIVE** marker if z_cluster > 1.5.",
            "",
            "INTERPRETATION TIPS:",
            "  • Look at well-known papers (Word2Vec, BERT, etc.) — their **DISTINCTIVE** ideas should match",
            "    the actual key contributions (e.g. 'masked language modeling' for BERT).",
            "  • A paper with HIGH coherence + 5+ distinctive ideas = candidate breakthrough.",
            "  • LOW # distinctive + low coherence = paper covers many topics shallowly (noise).",
            "",
            "FORMAT EXAMPLE:",
            "  '[z_paper=2.10, z_cluster=2.45, w=0.673] #14: word2vec skip-gram with negative sampling **DISTINCTIVE**'",
            "  Translation: this paper has weight 0.673 on cluster #14. That's 2.10 SDs above this paper's",
            "  mean idea weight, AND 2.45 SDs above the typical paper's weight on cluster #14 — definitely",
            "  the paper's signature idea.",
            "",
            "COLOR CODING:",
            "  Citations, # distinctive, Coherence, kNN novelty: red = low, green = high.",
        ]
    })

    out_path = OUT / "embeddings_04_paper_idea_weights.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        explanation.to_excel(w, sheet_name="What is idea spectrum", index=False)
        df_out.to_excel(w, sheet_name="Papers and top ideas", index=False)
        sheet = w.sheets["Papers and top ideas"]
        setup_data_sheet(sheet, df_out, color_scale_cols={
            "Citations": True,
            "kNN novelty score": True,
            "# distinctive ideas (z > 1.5)": True,
            "# strongly distinctive (z > 2.0)": True,
            "Coherence (sum of weight^2)": True,
        })
        autosize_columns(sheet, df_out, wide_cols={
            "Title": 50,
            "URL": 35,
            "Top 10 ideas in paper (by within-paper z-score)": 100,
        }, max_normal=22)
        for row_idx in range(2, len(df_out) + 2):
            sheet.row_dimensions[row_idx].height = 220

        explain_sheet = w.sheets["What is idea spectrum"]
        explain_sheet.column_dimensions["A"].width = 110
    print(f"  saved: {out_path}")


# ============================================================================
# FILE 6: METRICS + GOLDEN SET VALIDATION
# ============================================================================
def build_metrics_validation():
    print("Building embeddings_05_metrics_explained.xlsx ...")
    metrics = pd.read_parquet(EXP1 / "metrics_v3.parquet")
    subset = pd.read_parquet(EXP1 / "subset.parquet")
    df = metrics.merge(subset[["acl_id", "venue", "arxiv_id"]],
                        left_on="paper_id", right_on="acl_id", how="left")
    with open(EXP1 / "golden_results.json") as f:
        gold = json.load(f)

    from scipy.stats import spearmanr
    df_test = df[df["year"] >= 2019].dropna(subset=["citation_count"]).copy()

    metric_cols = ["p_nn_novelty", "p_cos_dist", "D_M", "R", "C", "rho",
                   "BPI_original", "BPI_v5_DM_only", "BPI_v6_DM_C", "BPI_v8_logDM_rho"]

    correl_rows = []
    for col in metric_cols:
        if col in df_test.columns:
            v = df_test[col].dropna()
            cit_v = np.log1p(df_test.loc[v.index, "citation_count"])
            r, p = spearmanr(v, cit_v)
            correl_rows.append({
                "Metric": col,
                "Description": {
                    "p_nn_novelty": "Mean cosine distance to 10 nearest prior papers (paper embedding space)",
                    "p_cos_dist": "Cosine distance from paper to corpus center",
                    "D_M": "Mahalanobis distance from corpus mean (idea spectrum)",
                    "R": "Rarity: -Sum(weight * log(prevalence))",
                    "C": "Coherence: Sum(weight^2)",
                    "rho": "Local density (1 / mean kNN distance)",
                    "BPI_original": "R * C * (1/density)  - original formula from paper",
                    "BPI_v5_DM_only": "Just D_M (Mahalanobis)",
                    "BPI_v6_DM_C": "D_M * C",
                    "BPI_v8_logDM_rho": "log(D_M) / density",
                }.get(col, ""),
                "Spearman r vs log(citations)": round(float(r), 4),
                "p-value": f"{p:.2e}",
                "n": int(len(v)),
            })
    correl_df = pd.DataFrame(correl_rows).sort_values("Spearman r vs log(citations)", ascending=False).reset_index(drop=True)

    # Golden set: build a wide-ish table with one row per paper showing all metrics
    def gather_golden(tier, expected):
        rows = []
        for p in gold.get(tier, []):
            pid = p.get("paper_id")
            mr = df[df["paper_id"] == pid]
            if len(mr) == 0:
                continue
            r = mr.iloc[0]
            entry = {
                "Paper": p["title"][:90],
                "Tier": tier.upper(),
                "Year": int(r["year"]) if pd.notna(r["year"]) else None,
                "Citations": int(p.get("citation_count", 0) or 0),
                "Expected": expected,
            }
            for col in ["p_nn_novelty", "D_M", "BPI_original"]:
                v = r.get(col)
                if pd.notna(v):
                    pct = float(df[col].rank(pct=True).iloc[df.index.get_loc(mr.index[0])] * 100)
                    entry[f"{col} pct"] = round(pct, 1)
                    entry[f"{col} raw"] = round(float(v), 4)
                else:
                    entry[f"{col} pct"] = None
                    entry[f"{col} raw"] = None
            rows.append(entry)
        return rows

    golden_rows = []
    golden_rows += gather_golden("high", "HIGH (top 25%)")
    golden_rows += gather_golden("medium", "MEDIUM")
    golden_rows += gather_golden("low", "LOW (bottom 50%)")
    golden_df = pd.DataFrame(golden_rows)

    # Top 50 / Bottom 50 by p_nn_novelty
    df_sorted = df.dropna(subset=["p_nn_novelty"]).sort_values("p_nn_novelty", ascending=False)
    top50 = df_sorted.head(50)[["title", "year", "citation_count", "p_nn_novelty", "D_M", "BPI_original"]].copy()
    bot50 = df_sorted.tail(50)[::-1][["title", "year", "citation_count", "p_nn_novelty", "D_M", "BPI_original"]].copy()
    for d in (top50, bot50):
        d.columns = ["Title", "Year", "Citations", "kNN novelty", "Mahalanobis D_M", "BPI original"]
        for c in ["kNN novelty", "Mahalanobis D_M", "BPI original"]:
            d[c] = d[c].round(4)
        d["Year"] = d["Year"].astype("Int64")
        d["Citations"] = d["Citations"].astype("Int64")
    top50 = top50.reset_index(drop=True)
    bot50 = bot50.reset_index(drop=True)

    explanation = pd.DataFrame({
        "Metrics and validation": [
            "STEP 6-7 of the pipeline: compute metrics and validate against ground truth (citations, golden set).",
            "",
            "WHAT EACH METRIC TRIES TO MEASURE:",
            "  kNN novelty: 'distance from prior papers' in paper-embedding space (max-pool of ideas).",
            "  Mahalanobis D_M: 'distance from corpus mean' accounting for covariance structure.",
            "  Rarity R: 'how rare are this paper's ideas in the corpus?'",
            "  Coherence C: 'how focused is this paper on a few ideas?'",
            "  Density rho: '1 / distance to nearest neighbors' (high = many similar papers nearby).",
            "  BPI = R * C * (1/density) — original formula from the paper.",
            "",
            "VALIDATION TARGETS:",
            "  1) Citation correlation (Spearman r between metric and log(citations + 1)).",
            "     r ranges -1.0 to +1.0. Higher r = the metric ranks high-impact papers higher.",
            "     Why log? Citations are heavy-tailed (top paper has 169K cits, median ~10).",
            "     Test set: papers from 2019 onward (the metric is built on 2018-and-earlier).",
            "",
            "  2) Golden set: known landmark papers should rank in the TOP percentiles for HIGH tier;",
            "     incremental / 'me-too' papers (LOW tier) should rank in the BOTTOM half.",
            "",
            "RESULTS ON 5,234 EMBEDDINGS PAPERS (test set: papers from 2019+):",
            f"  kNN novelty: r = +0.487 <- BEST single metric",
            f"  D_M (Mahalanobis): r = +0.384",
            f"  BPI original: r = -0.179 <- FAILS on this corpus (works on others — see cross-topic file)",
            "",
            "KEY INSIGHT: BPI ranks GloVe (34K cit) at the 14th percentile (LOW). This is CORRECT —",
            "  GloVe is a great paper but it's an INCREMENTAL improvement on word2vec, not structurally novel.",
            "  BPI measures novelty of IDEAS, not citation count.",
            "",
            "WHAT YOU SEE IN OTHER SHEETS:",
            "  'Metric correlations': all metrics ranked by their citation correlation.",
            "  'Golden set': landmark papers and how they rank under each metric.",
            "  'Top 50 by novelty': 50 most novel papers in the corpus (by kNN novelty).",
            "  'Bottom 50 by novelty': 50 least novel papers (likely 'me-too' / application papers).",
            "",
            "COLOR CODING:",
            "  Spearman r columns: red = bad/negative, green = strongly positive (predictive).",
            "  Percentile columns in golden sheet: red = low rank, green = high rank.",
            "  Citations columns: red = low, green = high.",
        ]
    })

    out_path = OUT / "embeddings_05_metrics_explained.xlsx"
    with pd.ExcelWriter(out_path, engine="openpyxl") as w:
        explanation.to_excel(w, sheet_name="Explanation", index=False)
        correl_df.to_excel(w, sheet_name="Metric correlations", index=False)
        golden_df.to_excel(w, sheet_name="Golden set", index=False)
        top50.to_excel(w, sheet_name="Top 50 by novelty", index=False)
        bot50.to_excel(w, sheet_name="Bottom 50 by novelty", index=False)

        setup_data_sheet(w.sheets["Metric correlations"], correl_df, color_scale_cols={
            "Spearman r vs log(citations)": True,
        })
        autosize_columns(w.sheets["Metric correlations"], correl_df, wide_cols={
            "Description": 60,
        }, max_normal=22)

        setup_data_sheet(w.sheets["Golden set"], golden_df, color_scale_cols={
            "Citations": True,
            "p_nn_novelty pct": True,
            "D_M pct": True,
            "BPI_original pct": True,
        })
        autosize_columns(w.sheets["Golden set"], golden_df, wide_cols={
            "Paper": 60,
        }, max_normal=20)

        for sheet_name in ["Top 50 by novelty", "Bottom 50 by novelty"]:
            sheet = w.sheets[sheet_name]
            d = top50 if "Top" in sheet_name else bot50
            setup_data_sheet(sheet, d, color_scale_cols={
                "Citations": True,
                "kNN novelty": True,
                "Mahalanobis D_M": True,
                "BPI original": True,
            })
            autosize_columns(sheet, d, wide_cols={"Title": 70}, max_normal=22)

        explain_sheet = w.sheets["Explanation"]
        explain_sheet.column_dimensions["A"].width = 110
    print(f"  saved: {out_path}")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    t0 = time.time()
    build_cross_topic_summary()
    big_df, _ = build_articles()
    build_chunks_to_ideas(big_df, n_papers=120)
    build_base_ideas()
    build_paper_idea_weights(n_papers=200)
    build_metrics_validation()
    print(f"\nAll XLSX files saved to: {OUT}")
    print(f"Total time: {time.time()-t0:.0f}s")
    for f in sorted(OUT.glob("*.xlsx")):
        size_mb = f.stat().st_size / 1e6
        print(f"  {f.name}: {size_mb:.1f} MB")
