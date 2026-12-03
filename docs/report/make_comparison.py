"""Feature comparison matrix: FaceGuard vs existing face-redaction options."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

Y, P, N = 2, 1, 0
tools = ["Manual masking in\nPremiere Pro / Resolve", "YouTube Studio\nFace blur",
         "deface\n(open-source CLI)", "Cloud face APIs\n(e.g. AWS Rekognition)", "FaceGuard\n(ours)"]
criteria = ["Runs\noffline,\non-device", "Free /\nopen\nsource", "Automatic\nface\ndetection",
            "Covers\nframes the\ndetector\nmisses", "Choose\nwhich people\nto hide", "Fix\nmisses\nby hand",
            "Any file,\nnot platform-\nlocked", "Strength\ntested vs a\nrecogniser", "Self-check\nof the\nexport"]
M = [
    [Y, P, N, Y, Y, Y, Y, N, N],   # manual editor (Resolve free; mask tracker; all manual)
    [N, Y, Y, P, Y, P, N, N, N],   # YouTube Studio
    [Y, Y, Y, N, N, N, Y, N, N],   # deface: per-frame detection, no review
    [N, N, Y, N, N, N, Y, N, N],   # cloud APIs: detection only, pay per use
    [Y, Y, Y, Y, Y, Y, Y, Y, Y],   # FaceGuard
]
col = {Y: "#2e7d4f", P: "#e3a72f", N: "#c9ccd1"}
sym = {Y: "✓", P: "~", N: "✗"}

fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
for r, row in enumerate(M):
    for c, v in enumerate(row):
        ax.add_patch(FancyBboxPatch((c + 0.07, r + 0.1), 0.86, 0.8, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=col[v], ec="white", lw=0))
        ax.text(c + 0.5, r + 0.5, sym[v], ha="center", va="center", fontsize=15,
                color="white" if v != N else "#6b7078", fontweight="bold")
    score = sum(row) / 2
    ax.text(len(criteria) + 0.15, r + 0.5, f"{score:g} / {len(criteria)}", va="center", fontsize=10.5,
            fontweight="bold" if r == len(M) - 1 else "normal", color="#0f2a4a")
ax.add_patch(plt.Rectangle((0.02, len(M) - 1 + 0.04), len(criteria) - 0.04, 0.92, fill=False, ec="#0f2a4a", lw=2))
ax.set_xlim(0, len(criteria) + 1.1); ax.set_ylim(len(M), -0.05)
ax.set_xticks([c + 0.5 for c in range(len(criteria))]); ax.set_xticklabels(criteria, fontsize=8.6)
ax.xaxis.tick_top()
ax.set_yticks([r + 0.5 for r in range(len(M))]); ax.set_yticklabels(tools, fontsize=9)
ax.get_yticklabels()[-1].set_fontweight("bold")
ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.text(len(criteria) + 0.15, -0.0, "Score", fontsize=9, color="#444", va="bottom")
handles = [plt.Rectangle((0, 0), 1, 1, fc=col[k]) for k in (Y, P, N)]
ax.legend(handles, ["Yes", "Partly (counted as ½)", "No"], loc="upper center", bbox_to_anchor=(0.45, -0.02),
          ncol=3, frameon=False, fontsize=9)
plt.tight_layout()
for out in sys.argv[1:]:
    fig.savefig(out, bbox_inches="tight", facecolor="white")
