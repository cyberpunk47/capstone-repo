"""
make_figures.py - draws every figure (no training; reads results/ only for Figures 1 and 2).

  fig0_ingress_egress.png  how the project works: what goes in, what the code does, what comes out
  fig0_network.png         the sensor network: where each column comes from and where our detector sits
  fig1_wsnds_lying_node.png    WSN-DS catch rate with and without the lie (needs e1)
  fig2_wsnbfsf_unseen_nodes.png  WSN-BFSF catch rate, random split vs unseen nodes (needs e6)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

from common import FIGURES, RESULTS

FIGURES.mkdir(parents=True, exist_ok=True)
INK, QUIET, EDGE = "#1f2328", "#57606a", "#8c959f"
BLUE, GREEN, RED, AMBER = "#dbe9f7", "#dcf1de", "#fbe3e3", "#fff1cc"


def box(ax, x, y, w, h, title, body="", fill="white", edge=EDGE, bold=True, size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                facecolor=fill, edgecolor=edge, linewidth=1.2))
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=INK)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=size - 1.5, color=QUIET,
                linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", color=INK)


def arrow(ax, x1, y1, x2, y2, text="", colour=EDGE, offset=(0, 0.9), size=8.5):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.3, shrinkA=2, shrinkB=2))
    if text:
        ax.text((x1 + x2) / 2 + offset[0], (y1 + y2) / 2 + offset[1], text, ha="center", va="bottom",
                fontsize=size, color=QUIET)


# ---------------------------------------------------------------------------------------------
# Figure 0a - ingress, processing, egress
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 7.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")
ax.text(1, 60.2, "How the project works: ingress (in) → processing → egress (out)", fontsize=15,
        fontweight="bold", color=INK, va="top")
for x0, w, label in [(0.5, 22, "INGRESS: what goes in"), (26, 46, "PROCESSING: what the code does"),
                     (75.5, 24, "EGRESS: what comes out")]:
    ax.add_patch(FancyBboxPatch((x0, 1), w, 53, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor="#f6f8fa", edgecolor="none"))
    ax.text(x0 + w / 2, 52, label, ha="center", fontsize=11.5, fontweight="bold", color=INK)

ingress = [("WSN-DS.csv", "374,661 rows · 5 classes\n(main dataset)", BLUE),
           ("WSN-BFSF.csv", "312,106 rows · 4 classes\n(second dataset)", BLUE),
           ("common.py", "column groups · seeds\none Random Forest recipe", "white"),
           ("s1 simulator", "our own LEACH network\nsender + receiver records", AMBER)]
step_centres = [45.3, 35.7, 26.1, 16.5, 6.9]           # vertical centre of processing steps 1-5
for (title, body, fill), centre in zip(ingress, [45.3, 35.7, 26.1, 6.9]):
    box(ax, 2, centre - 4.25, 19, 8.5, title, body, fill)
    arrow(ax, 21.6, centre, 27.6, centre)

steps = [("1. Load and sort columns", "self-reported (6) · observed (9) · identity (never used)"),
         ("2. Split rows: study vs exam", "RS random · TS time · UN unseen nodes · UA unseen attack"),
         ("3. Train the detectors", "STD-RF · BAL-RF · OBS-RF (ours) · MLP · ISO-F\n+ the 4 published pipelines (e13)"),
         ("4. Make the node lie (exam copies only)", "LIE-R copy honest CH · LIE-W worst case · LIE-S smart liar"),
         ("5. Score every detector", "REC · PREC · FAR · ACC · MF1 · CI95 · McNemar p")]
for i, (title, body) in enumerate(steps):
    y = 41.5 - i * 9.6
    box(ax, 28, y, 42, 7.6, title, body, GREEN if i == 2 else "white")
    if i < len(steps) - 1:
        arrow(ax, 49, y - 0.3, 49, y - 1.7)

egress = [("results/*.json", "one file per experiment\ne1–e14, s1–s4", "white"),
          ("FINAL_RESULTS.md / .docx", "comparison tables T1–T10\nabbreviation legend", GREEN),
          ("figures/*.png", "Fig 0a, 0b, 1, 2", "white"),
          ("results_check/ · results_verify/", "--check quick test\n--verify proof re-run", AMBER)]
for i, (title, body, fill) in enumerate(egress):
    box(ax, 77, 40 - i * 11.5, 21, 8.5, title, body, fill)
ax.plot([72.5, 72.5], [6.9, 44.25], color=EDGE, lw=1.3)          # one output line, branching to each file
ax.plot([70.6, 72.5], [6.9, 6.9], color=EDGE, lw=1.3)
for centre in [44.25, 32.75, 21.25, 9.75]:
    arrow(ax, 72.5, centre, 76.8, centre)
ax.text(50, 0.2, "run_all.py runs steps 1–5 for every experiment; show_results.py and make_figures.py write the egress files.",
        ha="center", fontsize=9, color=QUIET)
fig.savefig(FIGURES / "fig0_ingress_egress.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------------------------
# Figure 0b - the sensor network: where the data comes from and where the detector sits
# ---------------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 6.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")
ax.text(1, 49, "In the network: the detector sits at the sink and reads only what others counted", fontsize=15,
        fontweight="bold", color=INK, va="top")
members = [(16.9, 33.5), (14.7, 28.0), (14.0, 22.5), (14.7, 17.0), (16.9, 11.5)]   # on an arc around the CH
for i, (x, y) in enumerate(members):
    ax.add_patch(Circle((x, y), 2.1, facecolor=BLUE, edgecolor=EDGE))
    ax.text(x, y, "M", ha="center", va="center", fontsize=9, color=INK)
    arrow(ax, x + 2.0 * (36 - x) / 22, y + 2.0 * (22.5 - y) / 22, 36 - 4.4 * (36 - x) / 22, 22.5 - 4.4 * (22.5 - y) / 22)
ax.text(1, 6.0, "M = member node\n(senses, sends DATA)\n\nCH = cluster head\n(collects from members,\nforwards to the sink)",
        ha="left", va="center", fontsize=9, color=QUIET)
ax.add_patch(Circle((36, 22.5), 4.2, facecolor=RED, edgecolor="#cf222e", linewidth=1.6))
ax.text(36, 23.3, "CH", ha="center", va="center", fontsize=11, fontweight="bold", color=INK)
ax.text(36, 20.8, "attacker?", ha="center", va="center", fontsize=8, color="#cf222e")

arrow(ax, 40.3, 22.5, 55.5, 22.5, "forwarded DATA", "#1a7f37")
box(ax, 56, 16, 14, 13, "SINK", "base station\n(trusted, has power)", GREEN, size=11)

# the two kinds of columns
box(ax, 24, 33, 24, 12, "SELF-REPORTED (6)", "the node SAYS it: ADV_S, JOIN_S,\nSCH_S, DATA_S, Data_Sent_To_BS,\nExpaned_Energy → a liar can fake these",
    RED, edge="#cf222e", size=10)
box(ax, 24, 1.5, 24, 10.5, "OBSERVED (9)", "OTHERS COUNT it: Is_CH, ADV_R, JOIN_R,\nSCH_R, DATA_R, Rank, distances, send_code",
    GREEN, edge="#1a7f37", size=10)
arrow(ax, 36, 32.8, 36, 27.0, colour="#cf222e")
ax.text(37, 29.6, "the node writes these", fontsize=8.5, color="#cf222e")
arrow(ax, 36, 12.2, 36, 18.0, colour="#1a7f37")
ax.text(37, 14.2, "others count these", fontsize=8.5, color="#1a7f37")

# ingress -> detector -> egress
box(ax, 74.5, 28, 24, 13.5, "INGRESS to the detector", "observed counts reported by receivers,\nneighbours and the sink\n(MAC-protected in a real network)",
    BLUE, size=10)
box(ax, 74.5, 13.5, 24, 10.5, "OBS-RF (ours)", "Random Forest on the 9 observed\ncolumns; ignores self-reports", GREEN, edge="#1a7f37", size=10)
box(ax, 74.5, 1, 24, 9, "EGRESS from the detector", "alarm: \"cluster head X is attacking\"\n→ operator / isolate the node", AMBER, size=10)
arrow(ax, 70.3, 22.5, 74.2, 34.5)
arrow(ax, 86.5, 27.8, 86.5, 24.3)
arrow(ax, 86.5, 13.3, 86.5, 10.3)
fig.savefig(FIGURES / "fig0_network.png", dpi=170, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------------------------
# Figure 1 - WSN-DS: catch rate when the attacking cluster head lies
# ---------------------------------------------------------------------------------------------
mean = lambda v: sum(v) / len(v)
e1_path = RESULTS / "e1_lying_node.json"
if e1_path.exists():
    e1 = json.load(open(e1_path, encoding="utf-8"))["results"]
    detectors = [("standard", "STD-RF\n(15 columns)"), ("balanced", "BAL-RF\n(15 columns, balanced)"),
                 ("observed", "OBS-RF (ours)\n(9 observed columns)")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, (key, name) in enumerate(detectors):
        honest, lied = mean(e1[key]["honest"]), mean(e1[key]["copy_honest_CH"])
        ax.bar(i - 0.2, honest, 0.4, color="#4c72b0", label="HON: nobody lies" if i == 0 else None)
        ax.bar(i + 0.2, lied, 0.4, color="#dd8452", label="LIE-R: node copies an honest cluster head" if i == 0 else None)
        ax.text(i - 0.2, honest + 0.02, "%.2f" % honest, ha="center", fontsize=9)
        ax.text(i + 0.2, lied + 0.02, "%.2f" % lied, ha="center", fontsize=9)
    ax.set_xticks(range(len(detectors))); ax.set_xticklabels([d[1] for d in detectors], fontsize=9)
    ax.set_ylim(0, 1.2); ax.set_ylabel("REC, catch rate (WSN-DS, mean of 4 seeds)")
    ax.legend(fontsize=8, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "fig1_wsnds_lying_node.png", dpi=200)
    plt.close(fig)

# ---------------------------------------------------------------------------------------------
# Figure 2 - WSN-BFSF: per-class catch rate, random split vs unseen nodes
# ---------------------------------------------------------------------------------------------
e6_path = RESULTS / "e6_wsnbfsf_audit.json"
if e6_path.exists():
    b = json.load(open(e6_path, encoding="utf-8"))["results"]
    classes = ["blackhole", "forwarding", "flooding"]
    tests = [("T1_random_all", "RS: STD-RF"), ("T4_id_lookup_random", "RS: ID-LUT (no learning)"),
             ("T3_node_held_out_all", "UN: STD-RF"), ("T3_node_held_out_no_identity", "UN: NOID-RF")]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    width = 0.2
    for j, (key, name) in enumerate(tests):
        values = [b[key]["recall_" + c][0] for c in classes]   # lower end of the seed range
        ax.bar([i + (j - 1.5) * width for i in range(len(classes))], values, width=width, label=name)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(["Blackhole", "Selective forwarding", "Flooding"])
    ax.set_ylim(0, 1.3); ax.set_ylabel("REC, catch rate (WSN-BFSF)")
    ax.legend(fontsize=8, ncol=2, loc="upper center", frameon=False)
    fig.tight_layout(); fig.savefig(FIGURES / "fig2_wsnbfsf_unseen_nodes.png", dpi=200)
    plt.close(fig)
print("wrote figures to", FIGURES)
