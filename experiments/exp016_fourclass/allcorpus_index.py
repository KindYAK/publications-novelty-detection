#!/usr/bin/env python3
"""All-corpus index for the demo: search ALL ~442K arXiv papers (cs.CL/CV/LG/AI) by

  • free-text topic (semantic, optional),
  • the unified 4-class label (EARTH-QUAKER / FORGOTTEN-PIONEER / POPULAR-DERIV / ordinary),
  • one of the 10 named topics we built (diffusion_models, transformers, gans, ... ),
  • arXiv field,

and SORT by any geometric axis (relevance, originatorness=after_density, novelty-vs-prior=prior_nov,
fraction-of-neighbours-after=frac_after, earliness=n_before, or impact). All axes are CITATION-FREE except
'impact'. With no free-text query you get pure feature-ranked browsing inside a topic/class.

Free-text embeds through exp005/run_exp (OpenAI, same model as the stored vectors); the vector/feature
paths work offline. Query ≈100 ms over 442K."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from explore import load_corpus

EXP5 = Path(__file__).resolve().parent.parent / "exp005_summary_anomaly"
EMB = EXP5 / "embeddings"
META = Path(__file__).resolve().parent.parent / "exp011_arxiv_seismo"
DATA = Path(__file__).resolve().parent.parent.parent / "data/processed/v3/dataset_v3.parquet"
HERE = Path(__file__).resolve().parent
FILES = {"cs.CL": "cs_CL", "cs.CV": "cs_CV", "cs.LG": "cs_LG", "cs.AI": "cs_AI"}
HI, THR = 0.90, 0.77
CLASSES = ["EARTH-QUAKER", "FORGOTTEN-PIONEER", "POPULAR-DERIV", "ordinary"]
TOPICS = ["transformers", "reinforcement_learning", "gans", "graph_neural_networks", "object_detection",
          "neural_machine_translation", "knowledge_distillation", "diffusion_models", "federated_learning",
          "few_shot_meta_learning"]
# sort key -> (column on the result frame, human label).  'match' is relevance to the text query.
SORTS = {
    "релевантность (match)": "match",
    "оригинаторность v2 (бленд after_density × wake_lag)": "orig2",
    "оригинаторность (after_density)": "originator",
    "первопроходец клики (first_mover)": "fm",
    "опережение траектории (lead_years)": "lead",
    "слава волны (after_cit — как цитируют тех, кто пришёл ПОСЛЕ)": "wake",
    "влияние / цитирования": "impact",
    "новизна vs prior work": "prior_nov",
    "доля соседей ПОСЛЕ (frac_after)": "frac_after",
    "ранний в теме (n_before↓)": "earliness",
}


def _cls(o, i):
    if np.isnan(o) or np.isnan(i):
        return "ordinary"
    return ("EARTH-QUAKER" if i >= HI and o >= THR else "POPULAR-DERIV" if i >= HI
            else "FORGOTTEN-PIONEER" if o >= THR else "ordinary")


class AllCorpusIndex:
    def __init__(self):
        tt = pd.read_parquet(DATA, columns=["arxiv_id", "title"])
        tmap = dict(zip(tt["arxiv_id"].astype(str), tt["title"]))
        E, ids, fld = [], [], []
        for field, cat in FILES.items():
            e = np.load(sorted(EMB.glob(f"exp011_{cat}_n*.npy"))[0]).astype(np.float32)
            e /= (np.linalg.norm(e, axis=1, keepdims=True) + 1e-8)
            m = pd.read_parquet(META / f"meta_{cat}.parquet", columns=["arxiv_id"])
            E.append(e); ids.append(m["arxiv_id"].astype(str).values); fld += [field] * len(m)
        self.E = np.vstack(E)
        self.ids = np.concatenate(ids)
        self.field = np.array(fld)
        self.title = np.array([str(tmap.get(a, "")) for a in self.ids], dtype=object)
        n = len(self.ids)
        s = pd.Series(self.ids)
        corp = load_corpus().drop_duplicates("aidn").set_index("aidn")
        # geometric axes (within-year percentile ranks → comparable across years), citation-free except impact
        self.orig = s.map(corp["r_after_density"]).astype(float).values
        self.impact = s.map(corp["cit"]).astype(float).values
        self.prior_nov = s.map(corp.get("r_prior_nov")).astype(float).values
        self.frac_after = s.map(corp.get("r_frac_after")).astype(float).values
        self.earliness = (1 - s.map(corp.get("r_n_before")).astype(float)).values   # earlier = fewer before
        self.wake = s.map(corp.get("r_after_cit")).astype(float).values             # citedness of the wake
        lp = pd.read_parquet(HERE / "lead_arxiv.parquet").drop_duplicates("arxiv_id").set_index("arxiv_id")
        self.lead = s.map(lp["lead_pct"]).astype(float).values                      # within-year pct (for sort)
        self.lead_y = s.map(lp["lead_years"]).astype(float).values                  # raw years (for display)
        # clique-timing (era-normalized) + originator axis v2 = mean(after_density, wake_lag) — see
        # backward_report.html §8; graceful if the full-corpus batch hasn't been computed yet
        cq = HERE / "clique_all.parquet"
        if cq.exists():
            cf = pd.read_parquet(cq).drop_duplicates("arxiv_id").set_index("arxiv_id")
            self.fm = s.map(cf["r_fm"]).astype(float).values
            self.wl = s.map(cf["r_wl"]).astype(float).values
            self.orig2 = np.nanmean(np.vstack([self.orig, self.wl]), axis=0)
        else:
            self.fm = np.full(len(self.ids), np.nan)
            self.wl = np.full(len(self.ids), np.nan)
            self.orig2 = self.orig.copy()
        self.year = s.map(corp["yr"]).values
        self.cls = np.array([_cls(o, i) for o, i in zip(self.orig, self.impact)])
        # 10 named topics (precomputed keyword membership over all 442K)
        tm = pd.read_parquet(HERE / "topics_map.parquet").set_index("arxiv_id")
        tm = tm.reindex(self.ids).fillna(False)
        self.topics = {t: tm[t].values.astype(bool) for t in TOPICS if t in tm.columns}
        self._embedder = None

    def _embed(self, phrase):
        if self._embedder is None:
            sys.path.insert(0, str(EXP5))
            import run_exp
            self._embedder = run_exp.embed_texts
        q = np.asarray(self._embedder([phrase], f"exp016_q_{abs(hash(phrase)) % 10**10}")[0], dtype=np.float32)
        return q / (np.linalg.norm(q) + 1e-8)

    def _result(self, idx, score):
        return pd.DataFrame({
            "match": np.round(score[idx], 3), "class": self.cls[idx], "field": self.field[idx],
            "originator": np.round(self.orig[idx], 2), "orig2": np.round(self.orig2[idx], 2),
            "fm": np.round(self.fm[idx], 2), "impact": np.round(self.impact[idx], 2),
            "lead_years": np.round(self.lead_y[idx], 1), "wake": np.round(self.wake[idx], 2),
            "prior_nov": np.round(self.prior_nov[idx], 2), "frac_after": np.round(self.frac_after[idx], 2),
            "earliness": np.round(self.earliness[idx], 2), "year": self.year[idx],
            "arxiv_id": self.ids[idx], "title": self.title[idx]})

    def query(self, include=(), exclude=(), only_class=None, only_topic=None, only_field=None,
              sort_by="match", top=12):
        """Unified query. include/exclude are phrases (need OPENAI_API_KEY); leave include empty to browse a
        topic/class ranked purely by a geometric axis."""
        inc = [self._embed(p) for p in include if p and p.strip()]
        exc = [self._embed(p) for p in exclude if p and p.strip()]
        if inc:
            score = np.ones(len(self.E))
            for q in inc:
                score = np.minimum(score, self.E @ q)            # weakest include link governs
            mask = score > 0
        else:
            score = np.zeros(len(self.E)); mask = np.ones(len(self.E), dtype=bool)
        for ev in exc:
            veto = self.E @ ev > 0.40
            score = np.where(veto, -1.0, score); mask &= ~veto
        if only_class and only_class != "все":
            mask &= self.cls == only_class
        if only_field and only_field != "все":
            mask &= self.field == only_field
        if only_topic and only_topic != "все" and only_topic in self.topics:
            mask &= self.topics[only_topic]
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return self._result(idx, score)
        col = SORTS.get(sort_by, "match")
        key = {"match": score[idx], "originator": self.orig[idx], "orig2": self.orig2[idx],
               "fm": self.fm[idx], "impact": self.impact[idx],
               "lead": self.lead[idx], "wake": self.wake[idx],
               "prior_nov": self.prior_nov[idx], "frac_after": self.frac_after[idx],
               "earliness": self.earliness[idx]}[col]
        idx = idx[np.argsort(-np.nan_to_num(key, nan=-1.0))][:top]
        return self._result(idx, score)

    # back-compat shim for the old app entry point
    def search(self, include, exclude=(), only_class=None, only_topic=None, top=12):
        return self.query(include=include, exclude=exclude, only_class=only_class, only_field=only_topic, top=top)

    def seed(self, title_substr):
        hit = np.where(pd.Series(self.title).str.contains(title_substr, case=False, na=False, regex=False).values)[0]
        return (self.E[hit[0]], self.title[hit[0]], self.ids[hit[0]]) if len(hit) else (None, None, None)


if __name__ == "__main__":
    ix = AllCorpusIndex()
    print(f"index: {len(ix.ids):,} papers | classes "
          f"{ {c: int((ix.cls == c).sum()) for c in CLASSES} }")
    print(f"topics: { {t: int(v.sum()) for t, v in ix.topics.items()} }\n")
    # feature-only browse: highest-originator diffusion papers that are FORGOTTEN (no text query)
    print("=== FORGOTTEN-PIONEER in diffusion_models, ranked by originatorness (no text query) ===")
    r = ix.query(only_class="FORGOTTEN-PIONEER", only_topic="diffusion_models",
                 sort_by="оригинаторность (after_density)", top=6)
    for _, x in r.iterrows():
        print(f"  orig{x['originator']:.2f} cit{x['impact']:.2f} pnov{x['prior_nov']:.2f} ({x['year']}) {str(x['title'])[:50]}")
    print("\n=== EARTH-QUAKER in transformers, ranked by originatorness ===")
    r = ix.query(only_class="EARTH-QUAKER", only_topic="transformers",
                 sort_by="оригинаторность (after_density)", top=6)
    for _, x in r.iterrows():
        print(f"  orig{x['originator']:.2f} cit{x['impact']:.2f} pnov{x['prior_nov']:.2f} ({x['year']}) {str(x['title'])[:50]}")
