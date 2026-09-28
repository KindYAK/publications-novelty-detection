#!/usr/bin/env python3
"""Re-render the three figures of the Scientometrics version as Springer wants them: TIFF at 600 dpi
(combination art), plus PDF (vector) and a 600-dpi PNG, named Fig1..Fig3. The paper's own 300-dpi
PNGs in ../fig are left untouched."""
import pathlib, sys
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
PAPER = HERE.parent
sys.path.insert(0, str(PAPER))
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
NAMES = {"fig1_method.png": "Fig1", "fig2_map.png": "Fig2", "fig7_robustness.png": "Fig3"}
_orig = Figure.savefig


def patched(self, fname, *a, **k):
    base = NAMES.get(pathlib.Path(str(fname)).name)
    if base is None:                      # figures we do not ship: do not touch the paper's copies
        return
    _orig(self, OUT / f"{base}.tif", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    _orig(self, OUT / f"{base}.pdf", facecolor="white")
    _orig(self, OUT / f"{base}.png", dpi=600, facecolor="white")
    print("wrote", base)


Figure.savefig = patched
import paper_figs, paper_figs2  # noqa: E402  (module-level data loads)
paper_figs.fig1_method()
paper_figs.fig2_map()
paper_figs2.fig7_robustness()
