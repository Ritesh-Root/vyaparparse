import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

R = "eval/runs/cloud_keep/"
em = lambda n: json.load(open(R + n + ".score.json"))["overall"]["exact_match"] * 100
models = [("Qwen3.5-2B\nuntrained", "base_2b"), ("Qwen3.5-4B\nuntrained", "base_4b"), ("VyaparParse-2B\nfine-tuned on Adaption", "v2_2b"), ("VyaparParse-4B\nfine-tuned on Adaption", "v2_4b")]
t1 = [em(k + "_t1") for _, k in models]; t2 = [em(k + "_t2") for _, k in models]

S, T1, T2, INK, INK2, GRID = "#fcfcfb", "#2a78d6", "#eb6834", "#1f1f1e", "#5f5e58", "#e6e5e0"
plt.rcParams.update({"font.family": "Helvetica Neue", "font.size": 15})
fig, ax = plt.subplots(figsize=(12, 6.75), dpi=150)
fig.patch.set_facecolor(S); ax.set_facecolor(S)
w, gap = 0.36, 0.02
for i, (a, b) in enumerate(zip(t1, t2)):
    for j, (v, c) in enumerate([(a, T1), (b, T2)]):
        x = i + (j - 0.5) * (w + gap)
        ax.add_patch(FancyBboxPatch((x - w / 2, 0), w, v, boxstyle="round,pad=0,rounding_size=0.04", mutation_aspect=40, fc=c, ec="none"))
        ax.text(x, v + 1.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=16, color=INK, fontweight="bold" if i >= 2 else "normal")
ax.set_xlim(-0.6, 3.6); ax.set_ylim(0, 105)
ax.set_xticks(range(4)); ax.set_xticklabels([m for m, _ in models], color=INK, fontsize=13)
ax.set_yticks([0, 25, 50, 75, 100]); ax.set_yticklabels(["0", "25", "50", "75", "100%"], color=INK2, fontsize=12)
ax.yaxis.grid(True, color=GRID, lw=1); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
fig.text(0.06, 0.93, "Reading Hinglish kirana orders into exact JSON", fontsize=24, fontweight="bold", color=INK)
fig.text(0.06, 0.875, "Exact-match accuracy on hand-written test sets  ·  the fine-tuned 2B beats the untrained 4B by 30+ points on the blind set", fontsize=14, color=INK2)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(fc=T1, label="Test Set 1 (101 cases)"), Patch(fc=T2, label="Test Set 2, blind (102 cases)")],
          loc="upper left", frameon=False, fontsize=13, labelcolor=INK, bbox_to_anchor=(0.0, 1.0))
fig.text(0.06, 0.03, "Same prompt for every model · greedy decoding · Kaggle T4 · Adaptive Intelligence Challenge by Adaption × HackCulture", fontsize=11, color=INK2)
plt.subplots_adjust(left=0.06, right=0.97, top=0.82, bottom=0.17)
fig.savefig("docs/results_week1.png", facecolor=S)
print("ok", t1, t2)
