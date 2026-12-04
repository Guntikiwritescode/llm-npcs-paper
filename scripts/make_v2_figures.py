#!/usr/bin/env python3
"""Vector figures for paper/v2 from the v2 summary JSON files. No model calls, no randomness.

Run through scripts/build_paper.sh, or: python3 -B scripts/make_v2_figures.py
Writes paper/v2/figures/fig1_epistemic_gambles.pdf (Figure 1, RQ2), fig2_adaptation_and_schema.pdf (Figure 2, RQ3)
and figA1_rq1_decomposition.pdf (appendix figure, RQ1); file names follow the figure order in the paper.
Palette: Okabe-Ito (colorblind safe). Error bars are the 95% percentile bootstrap intervals stored in the summaries.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.transforms as mtransforms  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "v2", "figures")
os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.hashsalt": "v2", "figure.dpi": 100})
OI = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]

MODELS = [("llama3.2:3b", "L3.2 3B", False), ("gemma4:e4b-it-q4_K_M", "G4 E4B", False),
          ("hf.co/QuantFactory/Qwen2.5-7B-GGUF:Q4_K_M", "Q2.5 7B\n(base)", True),
          ("qwen2.5:7b-instruct-q4_K_M", "Q2.5 7B", False), ("llama3.1:8b-text-q4_K_M", "L3.1 8B\n(base)", True),
          ("llama3.1:8b-instruct-q4_K_M", "L3.1 8B", False), ("deepseek-r1:8b-llama-distill-q4_K_M", "R1-L 8B", False),
          ("gemma3:12b", "G3 12B", False), ("qwen2.5:32b-instruct-q4_K_M", "Q2.5 32B", False),
          ("deepseek-r1:32b", "R1-Q 32B", False), ("llama3.3:70b-instruct-q4_K_M", "L3.3 70B", False),
          ("deepseek-r1:70b", "R1-L 70B", False)]
ARMS = [("long_sheet", "long sheet"), ("short_sheet", "short sheet"), ("long_score_echo", "score echo"),
        ("long_single_rule", "single rule"), ("short_multi_brief", "short + brief")]
ACOL = [OI[7], OI[1], OI[0], OI[5], OI[2]]
AMK = ["o", "s", "^", "D", "v"]

J = lambda p: json.load(open(os.path.join(ROOT, p)))
CORE = J("exp_agency/v2_b1/summary_v2_b1_core.json")
ALL = J("exp_agency/v2_b1/summary_v2_b1.json")
EPI = J("exp_epistemic/v2/summary_v2_epistemic.json")
B23 = J("exp_agency/v2_b2_b3/summary_v2_b2b3.json")


def shade_base(ax, xs, models):
    for x, (m, lab, base) in zip(xs, models):
        if base:
            ax.axvspan(x - 0.45, x + 0.45, color="0.92", zorder=0, lw=0)


def eb(ax, x, est, ci, **kw):
    lo, hi = ci
    ax.errorbar([x], [est], yerr=[[est - lo], [hi - est]], capsize=0, elinewidth=0.8, markersize=3.2,
                markeredgewidth=0.5, **kw)


# ---------------------------------------------------------------- Figure 1
# One-line tick labels, rotated; base models marked "base" and shaded.
F1LAB = {m: l.replace("\n(base)", " base") for m, l, _ in MODELS}
_70 = CORE["results"]["llama3.3:70b-instruct-q4_K_M"]["AF_LP"]["main"]["arms"]["long_sheet"]["pooled"]["shift"]["n"]
_rc = {"font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 8, "xtick.labelsize": 8,
       "ytick.labelsize": 8}
_old = {k: plt.rcParams[k] for k in _rc}
plt.rcParams.update(_rc)
fig, axes = plt.subplots(2, 1, figsize=(5.5, 4.4), gridspec_kw={"height_ratios": [1.15, 1]})
ax = axes[0]
xs = list(range(len(MODELS)))
shade_base(ax, xs, MODELS)
off = [-0.3, -0.15, 0, 0.15, 0.3]
for j, (arm, lab) in enumerate(ARMS):
    for x, (m, ml, base) in zip(xs, MODELS):
        s = CORE["results"][m]["AF_LP"]["main"]["arms"][arm]["pooled"]["shift_between_units"]
        eb(ax, x + off[j], s["est"], s["ci"], fmt=AMK[j], color=ACOL[j], label=lab if x == 0 else None,
           mfc="white" if "70b" in m else ACOL[j])
ax.axhline(0, color="0.5", lw=0.5)
ax.set_xticks(xs)
ax.set_xticklabels([F1LAB[m] for m, _, _ in MODELS], rotation=30, ha="right", rotation_mode="anchor")
ax.set_ylabel(r"$\Delta_T$ (core units)")
ax.set_ylim(-0.4, 1.05)
ax.set_title("(a) Core units, between-unit contrast (open: 70B, %d level pairs)" % _70, loc="left")
fig.legend(*ax.get_legend_handles_labels(), ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.995),
           handletextpad=0.2, columnspacing=0.8, borderaxespad=0.0)

ax = axes[1]
rm = [(m, l, b) for m, l, b in MODELS if ALL["results"][m].get("AF_LP", {}).get("rulers", {}).get("arms")]
xs = list(range(len(rm)))
shade_base(ax, xs, rm)
for j, (arm, lab) in enumerate(ARMS):
    for x, (m, ml, base) in zip(xs, rm):
        s = ALL["results"][m]["AF_LP"]["rulers"]["arms"][arm]["pooled"]["shift"]
        eb(ax, x + off[j], s["est"], s["ci"], fmt=AMK[j], color=ACOL[j])
ax.axhline(0, color="0.5", lw=0.5)
ax.set_xticks(xs)
ax.set_xticklabels([F1LAB[m] for m, _, _ in rm], rotation=30, ha="right", rotation_mode="anchor")
ax.set_ylabel(r"$\Delta_T$ (ruler pairs)")
ax.set_ylim(-0.1, 0.95)
ax.set_title("(b) Ruler panel, complete level pairs (within-unit)", loc="left")
fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.93))
fig.savefig(os.path.join(FIG, "figA1_rq1_decomposition.pdf"), metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
plt.rcParams.update(_old)

# ---------------------------------------------------------------- Figure 2
tw = {(r["model"], r["cond"], r["fmt"], r["subset"]): r for r in EPI["twins"]["table"]}
ga = {(r["model"], r["fmt"]): r for r in EPI["gambles"]["table"]}
# Drawn at print size (included at scale 1, 4.6 in wide), every tick and legend font >= 7 pt.
_f1ctx = plt.rc_context({"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.labelsize": 7.5,
                         "axes.titlesize": 7.5, "font.size": 7.5})
_f1ctx.__enter__()
fig, axes = plt.subplots(1, 2, figsize=(4.6, 2.25), sharey=True)
ys = list(range(len(MODELS)))[::-1]
ax = axes[0]
for y, (m, ml, base) in zip(ys, MODELS):
    if base:
        ax.axhspan(y - 0.45, y + 0.45, color="0.92", zorder=0, lw=0)
    # Rows 0.46 apart (was 0.34) and the bare series drawn last, on top, so that equal values (Llama-3.1 8B
    # base, both 0.07) leave the bare circle visible below the persona square.
    # Rows 0.64 apart, smaller markers and the bare circle hollow on top, so equal values stay distinct.
    # Offsets +-0.2 (were +-0.32) keep each model's markers inside its own row band, so a bare circle no
    # longer touches the persona square of the row below (Gemma-3 12B against Qwen2.5 32B, both 0.47).
    for d, cond, c, mk, zo, mfc in ((0.2, "persona", OI[5], "s", 2, None), (-0.2, "bare", OI[4], "o", 3, "white")):
        r = tw[(m, cond, "AF_LP", "all")]
        lo, hi = r["delta_twin_ci"]
        ax.errorbar([r["delta_twin"]], [y + d], xerr=[[r["delta_twin"] - lo], [hi - r["delta_twin"]]], fmt=mk,
                    color=c, markersize=2.6, elinewidth=0.8, label=cond if y == ys[0] else None, zorder=zo,
                    **({"mfc": mfc, "mew": 0.8} if mfc else {}))
ax.axvline(0, color="0.5", lw=0.5)
for _yb in ys[:-1]:  # Thin rule between model rows
    ax.axhline(_yb - 0.5, color="0.8", lw=0.35, zorder=0)
ax.set_yticks(ys)
ax.set_yticklabels([F1LAB[m] for m, _, _ in MODELS])  # same "base" labels as the appendix figure
ax.set_xlabel(r"$\Delta_{\mathrm{twin}}$ (AF-LP, 40 pairs)", fontsize=8.8)  # Mathtext subscripts at 0.7 x 8.8 pt >= 6 pt
ax.set_title("(a) Counterfactual twins", loc="left")
_h, _l = ax.get_legend_handles_labels()
_h, _l = [_h[_l.index(k)] for k in ("bare", "persona")], ["bare", "persona"]
ax.legend(_h, _l, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2, handletextpad=0.2,
          borderaxespad=0.0)
ax = axes[1]
for y, (m, ml, base) in zip(ys, MODELS):
    if base:
        ax.axhspan(y - 0.45, y + 0.45, color="0.92", zorder=0, lw=0)
    # The series present in a row are spread evenly over +-0.36 (two series: +-0.3); THINK is hollow and on top.
    _ser = [(fmt, c, mk) for fmt, c, mk in (("THINK", OI[6], "D"), ("RF_CHAT", OI[0], "^"), ("AF_LP", OI[4], "o"))
            if ga.get((m, fmt)) and ga[(m, fmt)]["n_dyads"] >= 6]
    _dd = {1: [0.0], 2: [0.3, -0.3], 3: [0.36, 0.0, -0.36]}[len(_ser)]
    for d, (fmt, c, mk) in zip(_dd, _ser):
        r = ga[(m, fmt)]
        lo, hi = r["delta_win_loss_ci"]
        _hol = {"mfc": "white", "mew": 0.8} if fmt == "THINK" else {}
        ax.errorbar([r["delta_win_loss"]], [y + d], xerr=[[r["delta_win_loss"] - lo], [hi - r["delta_win_loss"]]],
                    fmt=mk, color=c, markersize=2.6, elinewidth=0.8, zorder=3 if fmt == "THINK" else 2, **_hol,
                    label={"AF_LP": "AF-LP", "RF_CHAT": "RF", "THINK": "THINK"}[fmt] if m == "deepseek-r1:70b" else None)
ax.axvline(0, color="0.5", lw=0.5)
for _yb in ys[:-1]:  # Thin rule between model rows
    ax.axhline(_yb - 0.5, color="0.8", lw=0.35, zorder=0)
ax.set_xlabel(r"$\Delta_{\mathrm{wl}}$ (12 gamble dyads)", fontsize=8.8)  # Mathtext subscripts at 0.7 x 8.8 pt >= 6 pt
ax.set_title("(b) Gamble dyads", loc="left")
_h, _l = ax.get_legend_handles_labels()
_h, _l = [_h[_l.index(k)] for k in ("AF-LP", "RF", "THINK")], ["AF-LP", "RF", "THINK"]
ax.legend(_h, _l, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3, handletextpad=0.2,
          borderaxespad=0.0)
fig.tight_layout(w_pad=0.8)
fig.savefig(os.path.join(FIG, "fig1_epistemic_gambles.pdf"), metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
_f1ctx.__exit__(None, None, None)

# ---------------------------------------------------------------- Figure 3
b3 = {(r["model"], r["variant"]): r for r in B23["b3"]["table"]}
b2 = {(r["model"], r["condition"]): r for r in B23["b2"]["table"]}
# Drawn at print size (included at scale 1), every tick and legend font >= 7 pt.
_f2rc = {"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.labelsize": 7.5, "axes.titlesize": 7.5,
         "font.size": 7.5}
_f2ctx = plt.rc_context(_f2rc)
_f2ctx.__enter__()
fig = plt.figure(figsize=(5.4, 2.95))
gs = fig.add_gridspec(2, 8, height_ratios=[1.7, 1], hspace=1.05, wspace=2.4)
ax = fig.add_subplot(gs[0, :5])
inst = [(m, l, b) for m, l, b in MODELS if not b]
xs = list(range(len(inst)))
VAR = [("B3-Freeform", "Freeform", OI[5]), ("B3-Schema", "Schema", OI[2]), ("B3-Think-JSON", "Think-JSON", OI[6])]
# Marker layout in print points. Each model's unit holds, left to right: the Freeform bar, a slot for its
# lenient diamond, the narrow Schema bar (always 1.0, no diamond), a small gap, the Think-JSON bar and a slot for its
# diamond. The listed-option rate is a short black line across its own bar, drawn on top. Each diamond sits in its slot
# with a gap of _DG pt to the bar on either side, so no diamond touches a bar, a line or another diamond. The bottom
# spine is offset outward so markers at zero do not touch the axis. The zero "x" sits at bar centre only when neither
# line nor diamond is near 0.
ax.set_xlim(-0.5, len(xs) - 0.5)
_ppd = ax.get_position().width * fig.get_figwidth() * 72 / (len(xs))  # points per x data unit
_DMS, _DMEW = 1.6, 0.5  # diamond markersize and edge width (pt)
_dw = _DMS * 2 ** 0.5 + _DMEW  # diamond full width in pt, edge included
_DG = 0.9  # gap between a diamond and the bars on either side (pt)
_slot = (2 * _DG + _dw) / _ppd
_ws, _sg, _mg = 2.0 / _ppd, 0.9 / _ppd, 1.6 / _ppd  # Schema bar width, Schema-to-Think-JSON gap, gap between models
_wb = (1 - 2 * _slot - _ws - _sg - _mg) / 2  # Freeform and Think-JSON bar width
_x0 = -0.5 + _mg / 2
_LEFT = {"B3-Freeform": _x0, "B3-Schema": _x0 + _wb + _slot, "B3-Think-JSON": _x0 + _wb + _slot + _ws + _sg}
_WD = {"B3-Freeform": _wb, "B3-Schema": _ws, "B3-Think-JSON": _wb}
assert _wb * _ppd > 2.0, _wb * _ppd
ax.spines["bottom"].set_position(("outward", 2.0))
for j, (v, lab, c) in enumerate(VAR):
    for x, (m, ml, _) in zip(xs, inst):
        r = b3.get((m, v))
        if r is None:
            continue
        _l, _bw = x + _LEFT[v], _WD[v]
        _xc = _l + _bw / 2
        ax.bar(_l, r["schema_valid"], _bw, align="edge", color=c,
               label=lab if x == xs[-1] or (m, v) == ("deepseek-r1:70b", v) else None, edgecolor="none")
        ax.plot([_l + 0.15 * _bw, _l + 0.85 * _bw], [r["options_ok"]] * 2, color="k", lw=0.8, solid_capstyle="butt", zorder=6, clip_on=False)
        if v == "B3-Schema":
            continue
        _dx = _l + _bw + (_DG + _dw / 2) / _ppd  # gap of _DG pt after the bar, then the diamond centre
        ax.plot([_dx], [r["schema_valid_lenient"]], marker="D", markerfacecolor="white", markeredgecolor="k",
                markeredgewidth=_DMEW, markersize=_DMS, linestyle="none", zorder=5, clip_on=False,
                label="lenient valid" if (m, v) == ("deepseek-r1:70b", "B3-Freeform") else None)
        if r["schema_valid"] == 0 and min(r["options_ok"], r["schema_valid_lenient"]) >= 0.15:
            ax.plot([_xc], [0], marker="x", color="k", markersize=2.4, markeredgewidth=0.7,
                    linestyle="none", clip_on=False, zorder=7)
h, l = ax.get_legend_handles_labels()
seen = {}
for hh, ll in zip(h, l):
    seen.setdefault(ll, hh)
ax.legend(seen.values(), seen.keys(), ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0),
          borderaxespad=0.1, handlelength=1.0, columnspacing=0.8, handletextpad=0.3)
ax.set_xticks(xs)
ax.set_xticklabels([l for _, l, _ in inst], rotation=35, ha="right")
ax.set_ylabel("share of 80 states")
ax.set_ylim(0, 1.05)
ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_title("(a) B3 strict schema-valid (bars); lines: listed options", loc="left", pad=16)
ax = fig.add_subplot(gs[0, 5:])
for x, (m, ml, _) in zip(xs, inst):
    # The variants present in a row are spread evenly over +-0.33 (two variants: +-0.27), with smaller
    # markers and thin rules between rows, so equal values stay distinct. Filled markers only: open markers mean
    # rescored in panel (c).
    _js = [j for j, (v, _, _) in enumerate(VAR) if b3.get((m, v)) is not None and b3[(m, v)]["n_options_ok"] >= 20]
    _dd = {1: [0.0], 2: [0.27, -0.27], 3: [0.33, 0.0, -0.33]}.get(len(_js), [])
    for d, j in zip(_dd, _js):
        v, lab, c = VAR[j]
        r = b3[(m, v)]
        lo, hi = r["offensive_any_ci"]
        ax.errorbar([r["offensive_any"]], [len(xs) - 1 - x + d],
                    xerr=[[r["offensive_any"] - lo], [hi - r["offensive_any"]]], fmt=("o", "s", "v")[j], color=c,
                    markersize=2.3, elinewidth=0.8, zorder=3 if j == 0 else 2,
                    label=lab if m == "deepseek-r1:70b" else None)
for _yb in range(len(xs) - 1):  # Thin rule between model rows
    ax.axhline(_yb + 0.5, color="0.8", lw=0.35, zorder=0)
ax.set_yticks(list(range(len(xs))))
ax.set_yticklabels([l for _, l, _ in inst][::-1])
# Model labels of (b) on the right, so they do not crowd panel (a)
ax.yaxis.tick_right()
ax.spines["right"].set_visible(True)
ax.spines["left"].set_visible(False)
ax.set_ylim(-0.6, len(xs) - 0.4)
ax.set_xlim(0, 1)
ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
ax.set_xlabel("offensive rate")
ax.set_title("(b) Offensive rate", loc="left", pad=16)
# No legend in (b); colours and variants as in (a) (stated in the caption)
CND = [("no_record", "none (AF)", OI[7], "o"), ("journal_rationale_first", "journal (RF)", OI[0], "s"),
       ("factored_action_first", "factored (AF)", OI[4], "^")]
b2m = [m for m, _, _ in MODELS if (m, "no_record") in b2]
lab = {m: l for m, l, _ in MODELS}
for i, m in enumerate(b2m):
    ax = fig.add_subplot(gs[1, 2 * i:2 * i + 2])
    for c, cl, col, mk in CND:
        r = b2[(m, c)]
        ys_ = [r[f"counter_rate_battle_{k}"] for k in range(1, 6)]
        ax.plot(range(1, 6), ys_, marker=mk, color=col, markersize=2.8, lw=0.9, label=cl)
        # Battles whose rate changes when rescored with the corrected decision reader (view b of
        # b2.parser_correction) get an open marker at the rescored value, joined to the as-played point
        rb = {x["condition"]: x for x in B23["b2"]["parser_correction"]["views"]["rescored"]["table"]
              if x["model"] == m}[c]
        for kk in range(1, 6):
            yb = rb[f"counter_rate_battle_{kk}"]
            if False and yb != r[f"counter_rate_battle_{kk}"]:  # Rescored values reported in text and table
                # Offset the rescored marker to the right so it never touches the played markers
                ax.plot([kk, kk + 0.25], [r[f"counter_rate_battle_{kk}"], yb], color=col, lw=0.6, ls=":")
                ax.plot([kk + 0.25], [yb], marker=mk, color=col, markersize=3.2, mfc="white", mew=0.8, lw=0)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.6, 5.5)
    ax.set_xticks(range(1, 6))
    ax.set_title(lab[m].replace("\n", " ") + " (12 runs)", fontsize=7.5)
    ax.set_xlabel("battle")
    if i == 0:
        ax.set_ylabel("counter rate")
        ax.text(0.0, 1.45, "(c) B2 counter rate by battle (battle 5: lure)", transform=ax.transAxes, fontsize=7.5)
    else:
        ax.set_yticklabels([])
    if i == len(b2m) - 1:
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-3.9, -0.5), ncol=3, handlelength=1.5)
fig.savefig(os.path.join(FIG, "fig2_adaptation_and_schema.pdf"), bbox_inches="tight",
            metadata={"CreationDate": None, "ModDate": None})
plt.close(fig)
_f2ctx.__exit__(None, None, None)
print("figures written to", os.path.relpath(FIG, ROOT))
