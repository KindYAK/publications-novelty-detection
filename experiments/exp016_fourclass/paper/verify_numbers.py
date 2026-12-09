#!/usr/bin/env python3
"""Check that every headline number in the manuscript still matches the result file it came from.

Run this before any submission. It walks a table of (result file, JSON path, expected string) and
reports anything the manuscript no longer contains, which is how a stale number gets caught after a
script is re-run. It does not parse the manuscript semantically; it checks presence of the formatted
value, which is enough to catch drift.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = sys.argv[1] if len(sys.argv) > 1 else "manuscript_short.md"
MS = (HERE / TARGET).read_text()


def g(obj, path):
    for k in path.split("/"):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def f3(x):
    return f"{float(x):.3f}"


def f2(x):
    return f"{float(x):.2f}"


def i0(x):
    return f"{int(x)}"


CHECKS = [
    # file, json path, formatter, label
    ("paper_stats.json", "singles_hi_impact/after_density/auc", f3, "axis AUC"),
    ("paper_stats.json", "singles_hi_impact/own citations (within-year pct)/auc", f3,
     "citations AUC"),
    ("paper_stats.json", "models_hi_impact/PURE-4 (LOFO logistic)/auc", f3, "trained PURE-4"),
    ("paper_stats.json", "models_hi_impact/FULL-9 (LOFO logistic)/auc", f3, "trained FULL-9"),
    ("paper_stats.json", "thresholds/originator_v1", f3, "originator threshold"),
    ("ablation_openai_large.json", "models/text-embedding-3-large/auc", f3, "3-large AUC"),
    ("ablation_openai_large.json", "models/text-embedding-3-large/spearman_with_openai", f3,
     "3-large rho"),
    ("ablation_openai_large.json", "models/text-embedding-3-small/auc", f3, "3-small rerun AUC"),
    ("ablation_embeddings.json", "models/all-MiniLM-L6-v2/auc", f3, "MiniLM AUC"),
    ("ablation_embeddings.json", "models/SciNCL/auc", f3, "SciNCL AUC"),
    ("ablation_embeddings.json", "models/SPECTER/auc", f3, "SPECTER AUC"),
    ("ablation_embeddings.json", "models/SPECTER/spearman_with_openai", f3, "SPECTER rho"),
    ("vocab_centrality.json", "q1_control_aucs/C1 contemporaneous centrality/auc", f3, "C1 AUC"),
    ("vocab_centrality.json", "q1_control_aucs/C2 FUTURE centrality (y+3..y+5)/auc", f3, "C2 AUC"),
    ("vocab_centrality.json", "q1_control_aucs/C3 drift toward future centre/auc", f3, "C3 AUC"),
    ("vocab_centrality.json", "q3_residual_key_test/auc_residual_on_C1_C2/auc", f3,
     "linear residual"),
    ("vocab_centrality.json", "q3_residual_key_test/auc_residual_nonparametric_grid/auc", f3,
     "grid residual"),
    ("vocab_centrality.json", "q3_residual_key_test/auc_residual_on_C1_only/auc", f3,
     "residual on C1"),
    ("vocab_centrality.json", "q3_residual_key_test/auc_residual_grid_on_C1_only/auc", f3,
     "grid residual on C1"),
    ("vocab_centrality.json", "q3_residual_key_test/auc_residual_grid_on_C2_only/auc", f3,
     "grid residual on C2"),
    ("vocab_centrality.json", "q3_residual_key_test/auc_residual_on_C2_only/auc", f3,
     "linear residual on C2"),
    ("vocab_centrality.json", "q4_logistic_lofo/C1+C2 (pure centrality)/auc", f3, "LOFO C1+C2"),
    ("vocab_centrality.json", "q4_logistic_lofo/C1+C2+after_density/auc", f3, "LOFO +axis"),
    ("vocab_centrality.json", "q2_correlations/rC2/spearman", f3, "corpus rho with C2"),
    ("vocab_centrality.json", "robustness_full_future_window_yr<=2021/after_density/auc", f3,
     "yr<=2021 axis"),
    ("vocab_centrality.json",
     "robustness_full_future_window_yr<=2021/residual_nonparametric/auc", f3,
     "yr<=2021 grid residual"),
    ("robustness_grid.json", "task_a/summary/full_cross_product/min", f3, "grid min"),
    ("robustness_grid.json", "task_a/summary/full_cross_product/max", f3, "grid max"),
    ("robustness_grid.json", "task_a/summary/full_cross_product/median", f3, "grid median"),
    ("robustness_grid.json", "task_b/windows/0/auc_truncated", f3, "W=1 AUC"),
    ("robustness_grid.json", "task_b/windows/1/auc_truncated", f3, "W=2 AUC"),
    ("robustness_grid.json", "task_b/windows/2/auc_truncated", f3, "W=3 AUC"),
    ("robustness_grid.json", "task_b/windows/3/auc_truncated", f3, "W=5 AUC"),
    ("cd_score.json", "auc/with_references/DI1_nok/auc", f3, "CD with refs"),
    ("cd_score.json", "auc/all/DI1_nok/auc", f3, "CD all"),
    ("baselines_delta.json", "r_kelly_forward/delta_vs_after_density", f3, "Kelly fwd delta"),
    ("baselines_delta.json", "r_arts_reuse_per_term/delta_vs_after_density", f3, "Arts delta"),
    ("citation_frames_eval.json", "E_gold_agreement/citer_orig_rate_citers>=10/auc", f3,
     "frames vs nominations"),
    ("citation_frames_eval.json", "E_gold_agreement/axis_on_same_subset/auc", f3,
     "axis on framed subset"),
    ("citation_frames_eval.json", "E_gold_agreement/citations_on_same_subset/auc", f3,
     "citations on framed subset"),
    ("citation_frames_eval.json", "E_gold_agreement/spearman_frames_vs_axis", f3,
     "rho frames vs axis"),
    ("citation_frames_eval.json", "A_within_field_year/after_density/auc", f3,
     "within field-year axis"),
    ("citation_frames_eval.json", "A_within_field_year/citation_count/auc", f3,
     "within field-year citations"),
    ("citation_frames_eval.json", "D_attenuation/1/auc", f3, "frame standard, >=10 citers"),
    ("citation_frames_eval.json", "D_attenuation/1/citations", f3, "citations, >=10 citers"),
    ("citation_frames_eval.json", "D_attenuation/5/auc", f3, "frame standard, >=80 citers"),
    ("citation_frames_eval.json", "C_subgroups/topic/cs.LG/auc", f3, "frame standard cs.LG"),
    ("citation_frames_eval.json", "C_subgroups/topic/cs.CV/auc", f3, "frame standard cs.CV"),
    ("cells_frames.json", "cells/conceptual earthquake/precision", f3, "cell CE precision"),
    ("cells_frames.json", "cells/conceptual earthquake/recall", f3, "cell CE recall"),
    ("cells_frames.json", "cells/conceptual earthquake/f1", f3, "cell CE F1"),
    ("cells_frames.json", "cells/popular derivative/precision", f3, "cell PD precision"),
    ("cells_frames.json", "cells/popular derivative/recall", f3, "cell PD recall"),
    ("cells_frames.json", "cells/popular derivative/f1", f3, "cell PD F1"),
    ("citation_frames.json", "n_links", lambda x: f"{int(x):,}", "resolved links"),
    ("citation_frames.json", "n_mentions", lambda x: f"{int(x):,}", "in-text mentions"),
    ("citation_frames_open.json", "n_links", lambda x: f"{int(x):,}", "open links"),
    ("examples.json", "PyTorch/axis", lambda x: f"{float(x):.2f}", "PyTorch axis"),
    ("examples.json", "MobileNetV2/axis", lambda x: f"{float(x):.2f}", "MobileNetV2 axis"),
    ("examples.json", "DistilBERT/axis", lambda x: f"{float(x):.2f}", "DistilBERT axis"),
    ("examples.json", "ALBERT/axis", lambda x: f"{float(x):.2f}", "ALBERT axis"),
    ("examples.json", "EfficientNet/axis", lambda x: f"{float(x):.2f}", "EfficientNet axis"),
    ("examples.json", "OpenAI Gym/axis", lambda x: f"{float(x):.2f}", "OpenAI Gym axis"),
    # ---- added December 2026: one route from every table of the submitted paper to a result file
    ("paper_stats.json", "corpus/n", lambda x: f"{int(x):,}", "corpus size"),
    ("cells_frames.json", "n", lambda x: f"{int(x):,}", "citation-frame contrast"),
    ("paper_stats.json", "singles_hi_impact/originator axis v2/auc", f3, "O2 AUC"),
    # Table 1
    ("paper_stats2.json", "impact_threshold_citations_by_year/2016", i0, "Table 1 threshold 2016"),
    ("paper_stats2.json", "impact_threshold_citations_by_year/2017", i0, "Table 1 threshold 2017"),
    ("paper_stats2.json", "impact_threshold_citations_by_year/2018", i0, "Table 1 threshold 2018"),
    # Table 3: paired differences, one-sided p, per-fold means
    ("paper_stats2.json", "delta_auc/after_density − own citations/delta", f3, "axis minus citations"),
    ("paper_stats2.json", "delta_auc/after_density − own citations/p_one_sided", f3,
     "axis minus citations p"),
    ("paper_stats2.json", "delta_auc/after_density − FULL-9 (pooled OOF)/delta", f3, "axis minus FULL-9"),
    ("paper_stats2.json", "delta_auc/after_density − FULL-9 (pooled OOF)/p_one_sided", f3,
     "axis minus FULL-9 p"),
    ("paper_stats2.json", "delta_auc/after_density − PURE-4 (pooled OOF)/delta", f3, "axis minus PURE-4"),
    ("paper_stats2.json", "delta_auc/O2 − after_density/delta", f3, "O2 minus axis"),
    ("paper_stats2.json", "delta_auc/O2 − after_density/p_one_sided", f3, "O2 minus axis p"),
    ("paper_stats2.json", "pooled_vs_perfold/after_density/mean_per_fold", f3, "axis per-fold mean"),
    ("paper_stats2.json", "pooled_vs_perfold/FULL-9/mean_per_fold", f3, "FULL-9 per-fold mean"),
    ("paper_stats2.json", "pooled_vs_perfold/PURE-4/mean_per_fold", f3, "PURE-4 per-fold mean"),
    ("paper_stats2.json", "pooled_vs_perfold/own citations/mean_per_fold", f3, "citations per-fold mean"),
    # Section 4.2 and Online Resource S6
    ("paper_stats.json", "ablation_full9/per_feature/after_density/delta", f3, "leave-axis-out drop"),
    ("paper_stats2.json", "max_statistic/null_free_max_ci/0", f3, "max-statistic lower"),
    ("paper_stats2.json", "max_statistic/null_free_max_ci/1", f3, "max-statistic upper"),
    ("paper_stats2.json", "contested/auc_without_contested", f3, "without contested"),
    ("paper_stats2.json", "contested/n", i0, "without contested n"),
    # Table 4
    ("paper_stats.json", "per_field/0/v1", f3, "Table 4 cs.CL axis"),
    ("paper_stats.json", "per_field/1/v1", f3, "Table 4 cs.CV axis"),
    ("paper_stats.json", "per_field/2/v1", f3, "Table 4 cs.LG axis"),
    # Table 5 and the text under it
    ("control_before_after.json", "auc/after-density (within-year pct)/auc", f3, "forward density, fresh draw"),
    ("control_before_after.json", "auc/before-density (within-year pct)/auc", f3, "backward density"),
    ("control_before_after.json", "auc/after minus before (within-year pct)/auc", f3, "density difference"),
    ("control_before_after.json", "auc/before-density (raw)/auc", f3, "backward density, raw"),
    ("control_before_after.json", "corr_AD_BD", f2, "forward-backward correlation"),
    ("control_before_after.json", "n_corr", lambda x: f"{int(x):,}", "papers scored both ways"),
    ("paper_stats2.json", "genre_split/resource/after_density", f3, "against resources"),
    ("paper_stats2.json", "genre_split/resource/own_citations", f3, "citations against resources"),
    ("paper_stats2.json", "genre_split/method-variant/after_density", f3, "against method variants"),
    ("paper_stats2.json", "genre_split/method-variant/own_citations", f3,
     "citations against method variants"),
    ("paper_stats2.json", "genre_split/positives median_orig", f3, "originator median"),
    ("paper_stats2.json", "genre_split/method-variant/median_orig_neg", f3, "method-variant median"),
    ("paper_stats2.json", "genre_split/resource/median_orig_neg", f3, "resource median"),
    # Table 7, left column (the right column is pinned above)
    ("../metrics4.json", "base/EARTH-QUAKER/P", f2, "Table 7 left CE precision"),
    ("../metrics4.json", "base/EARTH-QUAKER/R", f2, "Table 7 left CE recall"),
    ("../metrics4.json", "base/EARTH-QUAKER/F1", f2, "Table 7 left CE F1"),
    ("../metrics4.json", "base/POPULAR-DERIV/P", f2, "Table 7 left PD precision"),
    ("../metrics4.json", "base/POPULAR-DERIV/R", f2, "Table 7 left PD recall"),
    ("../metrics4.json", "base/POPULAR-DERIV/F1", f2, "Table 7 left PD F1"),
    ("../metrics4.json", "base/ORDINARY/R", f2, "Table 7 left ordinary recall"),
    ("../metrics4.json", "base/ORDINARY/F1", f2, "Table 7 left ordinary F1"),
    ("../metrics4.json", "base/FORGOTTEN-PION/P", f2, "Table 7 left FP precision"),
    ("../metrics4.json", "base/FORGOTTEN-PION/F1", f2, "Table 7 left FP F1"),
    # Table 8
    ("baselines_text.json", "auc/r_kelly_forward/auc", f3, "Kelly forward"),
    ("baselines_text.json", "auc/r_kelly_backward/auc", f3, "Kelly backward"),
    ("baselines_text.json", "auc/r_kelly_ratio/auc", f3, "Kelly ratio"),
    ("baselines_text.json", "auc/r_arts_new_terms/auc", f3, "Arts new terms"),
    ("baselines_text.json", "auc/r_arts_reuse/auc", f3, "Arts reuse"),
    ("baselines_text.json", "auc/r_arts_reuse_per_term/auc", f3, "Arts reuse per term"),
    ("baselines_delta.json", "r_arts_reuse_per_term/p_one_sided", f3, "Arts reuse per term p"),
    ("cd_score.json", "auc/with_references/DI5_nok/auc", f3, "disruption, five references"),
    ("cd_score.json", "auc/with_references/after_density/auc", f3, "axis on the same 79"),
    ("cd_score.json", "delta/with_references/DI1_nok/after_density_minus_this", f3,
     "axis minus disruption"),
    # Section 4.7: exact search
    ("full_index_probe.json", "full_index/m=200/auc", f3, "exact search, m = 200"),
    # Section 4.8 and Table S2
    ("citation_frames_open.json", "pool", lambda x: f"{int(x):,}", "open pool"),
    ("citation_frames_open.json", "n_fulltexts", lambda x: f"{int(x):,}", "full texts scanned"),
    ("citation_frames_eval.json", "n_scored_papers_after_excluding_nominations",
     lambda x: f"{int(x):,}", "papers with a score"),
    ("citation_frames_eval.json", "D_attenuation/0/n", lambda x: f"{int(x):,}", "Table S2 n at 5"),
    ("citation_frames_eval.json", "D_attenuation/0/auc", f3, "Table S2 axis at 5"),
    ("citation_frames_eval.json", "D_attenuation/2/n", lambda x: f"{int(x):,}", "Table S2 n at 20"),
    ("citation_frames_eval.json", "D_attenuation/2/auc", f3, "Table S2 axis at 20"),
    # Section 5.3
    ("paper_stats2.json", "underrated_placement/median_impact_pct", f3, "underrated median impact"),
]

OPTIONAL = {"citation_frames.json", "citation_frames_open.json", "cells_frames.json"}


def main():
    miss, ok, skipped = [], 0, []
    for fn, path, fmt, label in CHECKS:
        p = HERE / fn
        if not p.exists():
            skipped.append(f"{fn} (absent)")
            continue
        try:
            val = fmt(g(json.loads(p.read_text()), path))
        except (KeyError, IndexError, TypeError, ValueError) as e:
            miss.append(f"{label:24} {fn}:{path} -> unreadable ({e})")
            continue
        if val in MS:
            ok += 1
        else:
            miss.append(f"{label:24} {val} from {fn}:{path} NOT IN MANUSCRIPT")
    print(f"{ok}/{len(CHECKS) - len(skipped)} headline numbers present in {TARGET}")
    for s in skipped:
        print("  skipped:", s)
    for m in miss:
        print("  MISMATCH:", m)
    return 1 if miss else 0


if __name__ == "__main__":
    sys.exit(main())
