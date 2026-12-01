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
fig, ax = plt.subplots(figsize=(15, 10.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 82); ax.axis("off")
ax.text(1, 81.2, "How the project works: ingress (in) → processing → egress (out)", fontsize=15,
        fontweight="bold", color=INK, va="top")
ax.text(1, 78.2, "Colours: red = self-reported (a liar can fake it) · green = observed / ours · amber = the attacker or a test run",
        fontsize=9.5, color=QUIET, va="top")
for x0, w, label in [(0.5, 21.5, "INGRESS: what goes in"), (24.5, 49, "PROCESSING: what the code does"),
                     (76, 23.5, "EGRESS: what comes out")]:
    ax.add_patch(FancyBboxPatch((x0, 1), w, 73, boxstyle="round,pad=0.2,rounding_size=1.2",
                                facecolor="#f6f8fa", edgecolor="none"))
    ax.text(x0 + w / 2, 72, label, ha="center", fontsize=11.5, fontweight="bold", color=INK)
ax.text(61.5, 68.6, "what this step protects against", ha="center", fontsize=8.5, color=QUIET, style="italic")

STEP_H, PITCH, TOP_Y = 7.6, 9.4, 59.6           # step height, distance between steps, top of step 1
centre = lambda i: TOP_Y - i * PITCH + STEP_H / 2

ingress = [("WSN-DS.csv", "374,661 rows · 5 classes\n(main dataset, NS-2)", BLUE, 0),
           ("WSN-BFSF.csv", "312,106 rows · 4 classes\n(second dataset)", BLUE, 1),
           ("common.py", "column groups · 4 seeds\none Random Forest recipe", "white", 2),
           ("s1 simulator", "our own LEACH network\nsender + receiver records", AMBER, 3)]
for title, body, fill, step in ingress:
    box(ax, 2, centre(step) - 4.1, 18.5, 8.2, title, body, fill)
    arrow(ax, 21.1, centre(step), 26.4, centre(step))

steps = [("1. Sort the columns by who wrote them", "self-reported (6) · observed (9) · identifiers dropped", "white",
          "lies in self-reports;\nmemorising node IDs"),
         ("2. Split rows: study (70%) vs exam (30%)", "RS random · TS by time · UN unseen nodes · UA unseen attack", "white",
          "a lucky shuffle; seeing the\nfuture; memorised nodes"),
         ("3. Train the detectors (same RF recipe)", "STD-RF · BAL-RF (15 cols) · OBS-RF · OBS-BAL-RF (9, ours)\n"
          "STD/OBS-MLP · ISO-F · RULE-CH · ID-LUT · 4 papers (e13)", GREEN,
          "unfair models: only the\ncolumns differ"),
         ("4. Make the node lie (exam copy only)", "HON nobody lies · LIE-R copy honest CH\nLIE-W worst case · LIE-S smart liar (50 tries)",
          AMBER, "training data is\nnever touched"),
         ("5. Ring the alarm", "TOP = model's top guess (as papers)\nFA1 = tuned to exactly 1% false alarms", "white",
          "a model winning just by\nringing more often"),
         ("6. Score every detector", "REC · PREC · FAR · ACC · MF1 · AUC\nper class · range over 4 seeds", "white",
          "one lucky seed;\nhigh ACC hiding misses"),
         ("7. Prove it is real (e14, --verify)", "bootstrap CI95 · McNemar p-value\nfresh re-run = IDENTICAL numbers", GREEN,
          "luck; numbers nobody\ncan reproduce")]
for i, (title, body, fill, guard) in enumerate(steps):
    y = TOP_Y - i * PITCH
    box(ax, 26.5, y, 28.5, STEP_H, title, body, fill, size=9.5)
    ax.text(56.2, y + STEP_H / 2, guard, ha="left", va="center", fontsize=8.3, color=QUIET, linespacing=1.25)
    if i < len(steps) - 1:
        arrow(ax, 40.75, y - 0.3, 40.75, y - (PITCH - STEP_H) + 0.3)

# egress
def tall_box(x, y, w, h, title, lines, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                facecolor=fill, edgecolor=EDGE, linewidth=1.2))
    ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=10, fontweight="bold", color=INK)
    ax.text(x + 0.9, y + h - 4.4, lines, ha="left", va="top", fontsize=8.1, color=QUIET, linespacing=1.45)

tall_box(77.5, 56.5, 20.5, 12, "results/*.json", "one file per experiment\ne1–e14 (main), s1–s4 (simulator)\n"
         "every number, every seed", "white")
tall_box(77.5, 22.5, 20.5, 31.5, "results/FINAL_RESULTS.md",
         "A1–A3  abbreviations explained\n"
         "T1  papers re-run (e13)\nT2  main catch-rate table (e10, e12)\nT3  quality, nobody lies (e10, e2)\n"
         "T4  CI95 + McNemar (e14)\nT5  RF vs neural net (e1, e8)\nT6  per attack type (e10)\n"
         "T7  WSN-BFSF (e6, e11)\nT8  faked observed column (e3)\nT9  size and speed (e4)\n"
         "T10 simulator (s2–s4)\n+ figures + limitations", GREEN)
tall_box(77.5, 12, 20.5, 8, "figures/*.png", "0a this diagram · 0b the network\n1 lying node · 2 unseen nodes", "white")
tall_box(77.5, 2, 20.5, 8, "results_check/ · results_verify/", "--check: quick test, NOT results\n--verify: fresh re-run, compared",
         AMBER)
bus_x, out_y = 74.5, TOP_Y - 6 * PITCH + 0.9     # output line leaves step 7 low, under its side note
ax.plot([55, bus_x], [out_y, out_y], color=EDGE, lw=1.3)
ax.plot([bus_x, bus_x], [out_y, 62.5], color=EDGE, lw=1.3)
for y in [62.5, 38.25, 16, 6]:
    arrow(ax, bus_x, y, 77.3, y)
ax.text(50, 0.0, "run_all.py runs steps 1–7 for every experiment; show_results.py and make_figures.py write the egress files.",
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
