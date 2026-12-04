#!/usr/bin/env python3
"""Vector figures for paper/v5. No model calls, no randomness.

Run through scripts/build_paper.sh, or: python3 -B scripts/make_v5_figures.py

Writes into paper/v5/figures:
  fig1_system_and_tasks.pdf   system loop and the three interventions, with excerpts copied from the prompt appendix
  fig2_rq1_rules_vs_bio.pdf   RQ1 paired shifts with 95% intervals: (a) Gemma-4 E4B, six arms; (b) twelve-model sweep
  fig2_rq2_counterfactual.pdf, v2_*.pdf, fig_v4_b2_gemma.pdf   redrawn by the earlier figure scripts, with plain labels
RQ1 values are read from paper/v5/numbers.tex (run scripts/build_v5_numbers.py first), so the figure and the text
print the same numbers.
"""
import os
import re
import sys
import textwrap

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import matplotlib  # noqa: E402

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "paper", "v5", "figures")
NUM = os.path.join(ROOT, "paper", "v5", "numbers.tex")
MINUS = "\u2212"
LABELS = [("(a) Twins (earlier sweep)", "(a) Counterfactual sensitivity (bare prompt)"),
          ("persona minus bare (v2)", "persona " + MINUS + " bare"),
          ("persona+facts minus bare", "persona+facts " + MINUS + " bare"),
          ("persona+facts minus persona", "persona+facts " + MINUS + " persona"),
          ("Himilco minus Hannibal", "Himilco " + MINUS + " Hannibal"),
          ("(a) B3 strict schema-valid", "(a) State replay, strict schema-valid"),
          ("(c) B2 counter rate by battle", "(c) Single-flank task, counter rate by battle"),
          ("Gemma-4 E4B, B2 by battle", "Gemma-4 E4B, flank task by battle")]
_orig_set_text = mtext.Text.set_text


EXACT = {"Q2.5 7B": "Q2.5 7B Inst.", "L3.1 8B": "L3.1 8B Inst."}


def _set_text(self, s):
    if isinstance(s, str):
        s = EXACT.get(s, s)
        for a, b in LABELS:
            s = s.replace(a, b)
    return _orig_set_text(self, s)


mtext.Text.set_text = _set_text
META = {"CreationDate": None, "ModDate": None}
OI = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
SERIF = {"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "Times", "DejaVu Serif"],
         "mathtext.fontset": "stix", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
         "svg.hashsalt": "v5"}


def nums():
    x = open(NUM).read()
    d = {}
    for k, v in re.findall(r"\\defNUM\{([^}]*)\}\{((?:[^{}]|\{[^{}]*\})*)\}", x):
        d[k] = v.replace("$-$", "-").replace("{,}", ",")
    return d


def val(d, k):
    return float(d[k])


def ci(d, k):
    a, b = d[k].strip("[]").split(",")
    return float(a), float(b)


# ---------------------------------------------------------------- Figure 1
EX = {  # excerpts copied from paper/v5/sections/appendix_prompts.tex (abridged with ...)
    "rq1a": "Biography (3,689 words\non average):\n\u201c... - patience: 2 ...\u201d",
    "rq1b": "Rule beside the options:\n\u201cYou hate waiting; a year\nspent doing nothing\ngalls you.\u201d",
    "rq2a": "Original episode:\n\u201cSome of them want to give\ntheir citadel to a rich sea\npower ...\u201d",
    "rq2b": "Counterfactual twin:\n\u201cAll of them have agreed\nto give their citadel to a\nrich sea power ...\u201d",
    "rq3a": "Factored record:\n\u201cBattle 1: his horsemen\ncame round your left wing;\n... you lost.\u201d",
    "rq3b": "Battle 5 lure:\n\u201cRest your right wing on\nthe wood, and put reserves\nbehind that wing.\u201d",
}


def box(ax, x, y, w, h, text, fc="#FFFFFF", ec="#444444", size=8.5, bold=False, ha="center", lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=ec, lw=lw))
    tx = x + w / 2 if ha == "center" else x + 0.012
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size, fontweight="bold" if bold else "normal",
            linespacing=1.15)


def arrow(ax, p, q, rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.7, color="#444444",
                                 connectionstyle="arc3,rad=%s" % rad, linestyle=ls, shrinkA=1, shrinkB=1))


def fig_system(out):
    plt.rcParams.update(SERIF)
    fig = plt.figure(figsize=(5.5, 2.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # left: live loop
    ax.text(0.165, 0.965, "Live loop (one agent per ruler)", ha="center", va="center", fontsize=9, fontweight="bold")
    steps = ["Pre-272 BC tables",
             "Biography + integer traits\n+ rule brief at decision time\n+ turn memory",
             "Factored diplomacy + army menu\n(JSON grammar)",
             "Two-stage 272 BC checker",
             "Total War: ROME II engine"]
    hs = [0.085, 0.175, 0.13, 0.085, 0.085]
    y = 0.905
    cent = []
    for s, h in zip(steps, hs):
        y -= h
        box(ax, 0.012, y, 0.306, h, s, fc="#F4F4F4", size=8)
        cent.append((y, y + h))
        y -= 0.05
    for (lo, _), (_, hi2) in zip(cent[:-1], cent[1:]):
        arrow(ax, (0.165, lo), (0.165, hi2))
    # heir loop: engine back to tables
    ylo = (cent[-1][0] + cent[-1][1]) / 2
    yhi = (cent[0][0] + cent[0][1]) / 2
    arrow(ax, (0.318, ylo), (0.318, yhi), rad=0.12, ls="--")
    ax.text(0.39, (ylo + yhi) / 2, "ruler dies:\nheir\ngenerated\nfrom the\ntables", ha="center", va="center",
            fontsize=7, style="italic", color="#444444", linespacing=1.1)
    # right: interventions
    ax.text(0.72, 0.965, "Three interventions", ha="center", va="center", fontsize=9, fontweight="bold")
    rows = [("RQ1  Where do traits act?", "rq1a", "rq1b"),
            ("RQ2  Does the 272 BC cutoff hold?", "rq2a", "rq2b"),
            ("RQ3  Does a record of play help?", "rq3a", "rq3b")]
    y = 0.925
    for title, a, b in rows:
        ax.text(0.462, y - 0.012, title, ha="left", va="top", fontsize=8.5, fontweight="bold")
        y -= 0.06
        h = 0.215
        box(ax, 0.462, y - h, 0.26, h, EX[a], fc="#FFFFFF", size=7.5, ha="left")
        box(ax, 0.733, y - h, 0.26, h, EX[b], fc="#EEF5FB", size=7.5, ha="left")
        y -= h + 0.025
    ax.plot([0.449, 0.449], [0.03, 0.97], color="#BBBBBB", lw=0.5)
    fig.savefig(out, metadata=META)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 2 (RQ1)
G_ARMS = [("sheet", "long sheet (i)"), ("short", "short sheet (ii)"), ("echo", "score echo (iii)"),
          ("rule", "single rule (iv)"), ("brief", "short + brief (v)"), ("lbrief", "long + brief (vi)")]
S_ARMS = [("sheet", "long sheet", OI[7], "o"), ("short", "short sheet", OI[1], "s"), ("echo", "score echo", OI[0], "^"),
          ("rule", "single rule", OI[5], "D"), ("brief", "short + brief", OI[2], "v")]
SWEEP = [("llama32-3b", "L3.2 3B", False), ("gemma4-e4b", "G4 E4B", False), ("qwen25-7b-base", "Q2.5 7B base", True),
         ("qwen25-7b", "Q2.5 7B Inst.", False), ("llama31-8b-base", "L3.1 8B base", True), ("llama31-8b", "L3.1 8B Inst.", False),
         ("r1-8b", "R1-L 8B", False), ("gemma3-12b", "G3 12B", False), ("qwen25-32b", "Q2.5 32B", False),
         ("r1-32b", "R1-Q 32B", False), ("llama33-70b", "L3.3 70B", False), ("r1-70b", "R1-L 70B", False)]


def fig_rq1(out, d):
    plt.rcParams.update(SERIF)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.55), gridspec_kw={"width_ratios": [1, 1.75], "wspace": 0.55})
    for i, (k, lab) in enumerate(G_ARMS):
        e = val(d, "v4-g4arm-main-" + k)
        lo, hi = ci(d, "v4-g4arm-main-%s-ci" % k)
        c = OI[5] if k in ("rule", "brief", "lbrief") else OI[7]
        a1.errorbar(e, i, xerr=[[e - lo], [hi - e]], fmt="o", ms=3.5, color=c, elinewidth=0.9, capsize=1.5)
    a1.set_yticks(range(len(G_ARMS)))
    a1.set_yticklabels([lab for _, lab in G_ARMS])
    a1.invert_yaxis()
    a1.axvline(0, color="#999999", lw=0.5, zorder=0)
    a1.set_xlabel(r"paired shift $\Delta_T$")
    a1.set_title("(a) Gemma-4 E4B, all six arms", loc="left")
    # models with at least ten complete main-panel target pairs, as in the paired table of the paper
    rows = [m for m in SWEEP if int(d.get("v2-rq1-pair-%s-cdil-n" % m[0], "0")) >= 10]
    assert len(rows) == int(d["v2-rq1-pt-main-nrows"]), rows
    off = [-0.28, -0.14, 0.0, 0.14, 0.28]
    for j, (k, lab, c, mk) in enumerate(S_ARMS):
        for i, (m, _, _) in enumerate(rows):
            key = "v2-rq1-pair-%s-%s" % (m, k)
            if key not in d:
                continue
            e = val(d, key)
            lo, hi = val(d, key + "-lo"), val(d, key + "-hi")
            a2.errorbar(e, i + off[j], xerr=[[e - lo], [hi - e]], fmt=mk, ms=2.6, color=c, elinewidth=0.6,
                        capsize=0, label=lab if i == 0 else None)
    for i, (_, _, base) in enumerate(rows):
        if base:
            a2.axhspan(i - 0.45, i + 0.45, color="#000000", alpha=0.06, lw=0, zorder=0)
    a2.set_yticks(range(len(rows)))
    a2.set_yticklabels([lab for _, lab, _ in rows])
    a2.invert_yaxis()
    a2.axvline(0, color="#999999", lw=0.5, zorder=0)
    a2.set_xlabel(r"paired shift $\Delta_T$")
    a2.set_title("(b) Sweep, arms (i) to (v)", loc="left")
    fig.legend(*a2.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=5,
               frameon=False, handletextpad=0.2, columnspacing=1.0)
    fig.savefig(out, metadata=META, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return [m for m, _, _ in rows]


def redraw_earlier(out_dir):
    import make_v3_figures as F3
    import make_v4_figures as F4
    plt.rcParams.update({"svg.hashsalt": "v5"})
    S = F3.load(F3.F_EPI)
    F3.fig_rq2(S, os.path.join(out_dir, "fig2_rq2_counterfactual.pdf"))
    F3.import_v2_figures(out_dir)
    F4.build(out_dir)


def build(out_dir=OUT):
    os.makedirs(out_dir, exist_ok=True)
    d = nums()
    redraw_earlier(out_dir)
    fig_system(os.path.join(out_dir, "fig1_system_and_tasks.pdf"))
    rows = fig_rq1(os.path.join(out_dir, "fig2_rq1_rules_vs_bio.pdf"), d)
    print("wrote figures; RQ1 sweep rows:", len(rows))


if __name__ == "__main__":
    build()
