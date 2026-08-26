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
