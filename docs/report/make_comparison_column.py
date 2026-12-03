"""Column-width comparison matrix (criteria as rows, tools as columns) for the IEEE paper."""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

Y, P, N = 2, 1, 0
tools = ["Manual\nvideo\neditor", "YouTube\nStudio", "deface\n(CLI)", "Cloud\nface\nAPIs", "Face-\nGuard\n(ours)"]
criteria = ["Runs offline, on-device", "Free / open source", "Automatic face detection",
            "Covers frames the\ndetector misses", "Choose which people to hide", "Fix misses by hand",
            "Any file, not platform-locked", "Strength tested\nagainst a recogniser", "Self-check of the export"]
M = [[Y, P, N, Y, Y, Y, Y, N, N], [N, Y, Y, P, Y, P, N, N, N], [Y, Y, Y, N, N, N, Y, N, N],
     [N, N, Y, N, N, N, Y, N, N], [Y, Y, Y, Y, Y, Y, Y, Y, Y]]
col = {Y: "#2e7d4f", P: "#e3a72f", N: "#d3d6db"}
sym = {Y: "✓", P: "~", N: "✗"}
fig, ax = plt.subplots(figsize=(3.5, 4.3), dpi=300)
for t, row in enumerate(M):
    for c, v in enumerate(row):
        ax.add_patch(FancyBboxPatch((t + 0.08, c + 0.1), 0.84, 0.8, boxstyle="round,pad=0,rounding_size=0.1", fc=col[v], lw=0))
        ax.text(t + 0.5, c + 0.52, sym[v], ha="center", va="center", fontsize=8.5, fontweight="bold",
                color="white" if v != N else "#6b7078")
    ax.text(t + 0.5, len(criteria) + 0.45, f"{sum(row)/2:g}/9", ha="center", va="center", fontsize=7.5,
            fontweight="bold", color="#0f2a4a")
ax.add_patch(plt.Rectangle((4.02, 0.03), 0.96, len(criteria) - 0.06, fill=False, ec="#0f2a4a", lw=1.4))
ax.set_xlim(0, len(M)); ax.set_ylim(len(criteria) + 0.9, 0)
ax.set_xticks([t + 0.5 for t in range(len(M))]); ax.set_xticklabels(tools, fontsize=6.3)
ax.xaxis.tick_top(); ax.get_xticklabels()[-1].set_fontweight("bold")
ax.set_yticks([c + 0.5 for c in range(len(criteria))] + [len(criteria) + 0.45])
ax.set_yticklabels(criteria + ["Score"], fontsize=6.3); ax.get_yticklabels()[-1].set_fontweight("bold")
ax.tick_params(length=0, pad=2)
for s in ax.spines.values(): s.set_visible(False)
handles = [plt.Rectangle((0, 0), 1, 1, fc=col[k]) for k in (Y, P, N)]
ax.legend(handles, ["Yes", "Partly (½)", "No"], loc="upper center", bbox_to_anchor=(0.35, 0.0), ncol=3,
          frameon=False, fontsize=6.3, handlelength=1, columnspacing=1)
plt.tight_layout()
for out in sys.argv[1:]:
    fig.savefig(out, bbox_inches="tight", facecolor="white")
