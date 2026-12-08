"""Q1(e) - experimental-protocol diagram (data flow, where each transformation is fitted, when test is used)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import FIGS

fig, ax = plt.subplots(figsize=(13, 6.2))
ax.set_xlim(0, 13); ax.set_ylim(0, 6.2); ax.axis("off")


def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="k", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, wrap=True)


def arrow(x1, y1, x2, y2, txt=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, lw=1))
    if txt:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + .12, txt, fontsize=7, ha="center", style="italic")


box(0.2, 2.6, 2.0, 1.0, "UCI Adult (OpenML 1590)\n48,842 rows\n-52 exact duplicates", "#eeeeee")
box(2.8, 2.6, 2.0, 1.0, "Stratified split\nseed = 42\n60 / 20 / 20", "#ffe9b3")
arrow(2.2, 3.1, 2.8, 3.1)
box(5.4, 4.5, 2.2, 1.0, "TRAIN 29,274\n5-fold stratified CV\n(tuning, OOF predictions)", "#cfe8ff")
box(5.4, 2.6, 2.2, 1.0, "VALIDATION 9,758\nmodel diagnostics, errors,\nrobustness, bootstrap", "#d8f5d0")
box(5.4, 0.7, 2.2, 1.0, "TEST 9,758\nlocked until step 5e", "#ffd6d6")
for yy in (5.0, 3.1, 1.2):
    arrow(4.8, 3.1, 5.4, yy)
box(8.2, 4.5, 2.6, 1.0, "Pipeline per fold:\nnum: impute + scale | cat: impute + one-hot\n(fit on training fold only)", "#cfe8ff")
arrow(7.6, 5.0, 8.2, 5.0)
box(8.2, 2.6, 2.4, 1.0, "Frozen candidates\n(hyper-params + selection\nrule written to JSON)", "#e6dcff")
arrow(9.4, 4.5, 9.4, 3.6, "best CV Macro-F1")
arrow(7.6, 3.1, 8.2, 3.1)
box(11.0, 1.6, 1.8, 1.4, "ONE final test\nevaluation of all\nfrozen candidates", "#ffd6d6")
arrow(10.6, 3.1, 11.4, 3.0)
arrow(7.6, 1.2, 11.0, 1.9, "used once")
ax.text(0.2, 0.2, "Rule: no transformation, feature selection or hyper-parameter is fitted on validation/test rows; "
        "test metrics never feed back into any choice.", fontsize=8)
fig.tight_layout(); fig.savefig(FIGS / "q1_protocol.pdf"); plt.close(fig)
