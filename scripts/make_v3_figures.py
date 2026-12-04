#!/usr/bin/env python3
"""Vector figures for paper/v3 from the v3 summary JSON files. No model calls, no randomness.

Run through scripts/build_paper.sh, or: python3 -B scripts/make_v3_figures.py [--selftest]

Uses the rcParams, Okabe-Ito palette, base-model shading and fixed PDF metadata of scripts/make_v2_figures.py.
Summary shapes are the ones documented in scripts/build_v3_numbers.py. Draws
  fig2_rq2_counterfactual.pdf  RQ2: bare-twin delta (v2), and Delta_twin contrasts persona+facts - bare,
                               persona+facts - persona, Himilco - Hannibal (10 Carthaginian pairs)
and redraws the v2 figures (see the note above FIGS).
A figure whose summary is missing is skipped with a printed MISSING line (exit code 0). Error bars are the 95%
intervals stored in the summaries. --selftest draws every figure from small synthetic summaries into a temporary
folder. Writes figures/manifest.json with the md5 of each PDF written.
"""
import hashlib
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(ROOT, "paper", "v3", "figures")
F_B1 = os.path.join(ROOT, "exp_agency/v3_b1/summary_v3_b1.json")
F_EPI = os.path.join(ROOT, "exp_epistemic/v3/summary_v3_epistemic.json")
F_B23 = os.path.join(ROOT, "exp_agency/v3_b2_b3/summary_v3_b2b3.json")

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "legend.fontsize": 6.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "svg.hashsalt": "v3", "figure.dpi": 100})
OI = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
META = {"CreationDate": None, "ModDate": None}

MODELS = [("llama3.2:3b", "L3.2 3B", False), ("gemma4:e4b-it-q4_K_M", "G4 E4B", False),
          ("hf.co/QuantFactory/Qwen2.5-7B-GGUF:Q4_K_M", "Q2.5 7B base", True),
          ("qwen2.5:7b-instruct-q4_K_M", "Q2.5 7B", False), ("llama3.1:8b-text-q4_K_M", "L3.1 8B base", True),
          ("llama3.1:8b-instruct-q4_K_M", "L3.1 8B", False), ("deepseek-r1:8b-llama-distill-q4_K_M", "R1-L 8B", False),
          ("gemma3:12b", "G3 12B", False), ("qwen2.5:32b-instruct-q4_K_M", "Q2.5 32B", False),
          ("deepseek-r1:32b", "R1-Q 32B", False), ("llama3.3:70b-instruct-q4_K_M", "L3.3 70B", False),
          ("deepseek-r1:70b", "R1-L 70B", False)]
ARMS = [("long_sheet", "long sheet"), ("short_sheet", "short sheet"), ("long_score_echo", "score echo"),
        ("long_single_rule", "single rule"), ("short_multi_brief", "short + brief"),
        ("long_multi_brief", "long + brief")]
ACOL = [OI[7], OI[1], OI[0], OI[5], OI[2], OI[6]]
AMK = ["o", "s", "^", "D", "v", "P"]
B2_CONDS = [("no_record_af", "no record", OI[7]), ("factored_af", "factored", OI[2]), ("journal_af", "journal", OI[5])]


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def load(path):
    if not os.path.exists(path):
        print("MISSING summary (figure skipped):", os.path.relpath(path, ROOT))
        return None
    return json.load(open(path))


def shade_base(ax, xs, models, horizontal=False):
    for x, (m, lab, base) in zip(xs, models):
        if base:
            (ax.axhspan if horizontal else ax.axvspan)(x - 0.45, x + 0.45, color="0.92", zorder=0, lw=0)


def eb(ax, x, est, ci, **kw):
    lo, hi = ci if ci else (est, est)
    ax.errorbar([x], [est], yerr=[[est - lo], [hi - est]], capsize=0, elinewidth=0.8, markersize=3.2,
                markeredgewidth=0.5, **kw)


def fig_rq1(S, out):
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    xs = list(range(len(MODELS)))
    shade_base(ax, xs, MODELS)
    off = [-0.325 + 0.13 * j for j in range(len(ARMS))]
    for j, (arm, lab) in enumerate(ARMS):
        for x, (m, ml, base) in zip(xs, MODELS):
            s = (((((S.get("results", {}).get(m) or {}).get("AF_LP") or {}).get("main") or {}).get("arms") or {})
                 .get(arm) or {}).get("pooled", {}).get("shift")
            if s and s.get("est") is not None:
                eb(ax, x + off[j], s["est"], s.get("ci"), fmt=AMK[j], color=ACOL[j], label=lab)
    ax.axhline(0, color="0.5", lw=0.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l, _ in MODELS], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylabel(r"$\Delta_T$ (paired units)")
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    fig.legend(list(seen.values()), list(seen), ncol=6, frameon=False, loc="upper center",
               bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, metadata=META)
    plt.close(fig)


def fig_rq2(S, out):
    """(a) Delta_twin under the bare prompt (v2 rows). (b) Persona contrasts on Delta_twin: v2 persona minus bare and the
    three v3 controls; the band marks the largest cross-server |Delta P| of the RQ2 invariance check."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(5.5, 2.55), sharey=True, gridspec_kw={"width_ratios": [1, 1.5]})
    ys = list(range(len(MODELS)))[::-1]
    for ax in (a1, a2):
        shade_base(ax, ys, MODELS, horizontal=True)
        ax.axvline(0, color="0.5", lw=0.5)
    tw = {r["model"]: r for r in S.get("twins", []) if r.get("cond") == "bare" and r.get("fmt") == "AF_LP"}
    for y, (m, ml, base) in zip(ys, MODELS):
        r = tw.get(m)
        if r:
            lo, hi = r["ci"]
            a1.errorbar([r["delta"]], [y], xerr=[[r["delta"] - lo], [hi - r["delta"]]], fmt="o", color=OI[4],
                        markersize=2.6, elinewidth=0.8)
    a1.set_yticks(ys)
    a1.set_yticklabels([l for _, l, _ in MODELS])
    a1.set_xlabel(r"$\Delta_{\mathrm{twin}}$, bare prompt")
    a1.set_title("(a) Twins (earlier sweep)", loc="left")
    inv = (((S.get("invariance") or {}).get("check_ctx_e")) or {}).get("max_abs_delta_p")
    if inv:
        a2.axvspan(-inv, inv, color="0.88", lw=0, zorder=0)
    pmb = {r["model"]: (r["delta_twin_persona_minus_bare"], r["delta_twin_persona_minus_bare_ci"])
           for r in ((S.get("v2_rq2") or {}).get("twins") or {}).get("persona_minus_bare", [])
           if r.get("fmt") == "AF_LP" and r.get("subset") == "all"}
    ser = [(pmb, "persona minus bare (v2)", OI[0], "o"),
           ({r["model"]: (r["est"], r["ci"]) for r in S.get("persona_facts", [])}, "persona+facts minus bare", OI[5], "s"),
           ({r["model"]: (r["est"], r["ci"]) for r in S.get("persona_facts_vs_persona", [])}, "persona+facts minus persona", OI[6], "D"),
           ({r["model"]: (r["est"], r["ci"]) for r in S.get("persona_noname", [])}, "Himilco minus Hannibal", OI[2], "^")]
    for d, (rows, lab, c, mk) in zip((0.27, 0.09, -0.09, -0.27), ser):
        for y, (m, ml, base) in zip(ys, MODELS):
            if m not in rows:
                continue
            e, (lo, hi) = rows[m]
            a2.errorbar([e], [y + d], xerr=[[e - lo], [hi - e]], fmt=mk, color=c, markersize=2.3, elinewidth=0.7,
                        label=lab)
    a2.set_xlabel(r"Change in $\Delta_{\mathrm{twin}}$")
    a2.set_title("(b) Persona contrasts", loc="left")
    h, l = a2.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    a2.legend(list(seen.values()), list(seen), frameon=False, loc="upper center", bbox_to_anchor=(0.32, -0.2),
              ncol=2, handletextpad=0.2, columnspacing=0.8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(out, metadata=META)
    plt.close(fig)


def fig_rq3(S, out):
    inst = [(m, l, b) for m, l, b in MODELS if not b]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3))
    ax = axes[0]
    b2 = {(r["model"], r["condition"]): r for r in (S.get("b2") or {}).get("table", [])}
    xs = list(range(len(inst)))
    for j, (c, lab, col) in enumerate(B2_CONDS):
        for x, (m, ml, _) in zip(xs, inst):
            r = b2.get((m, c))
            if r is not None:
                eb(ax, x + (j - 1) * 0.22, r["battles_2_to_4_rate"], r.get("battles_2_to_4_ci"), fmt="o", color=col,
                   label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l, _ in inst], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Win rate, battles 2 to 4")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("(a) B2 record conditions", loc="left")
    h, l = ax.get_legend_handles_labels()
    seen = {}
    for hh, ll in zip(h, l):
        seen.setdefault(ll, hh)
    ax.legend(list(seen.values()), list(seen), frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    ax = axes[1]
    sp = {r["model"]: r for r in (S.get("b3") or {}).get("same_polity", [])}
    vals = [(x, sp[m]["jsd"]) for x, (m, ml, _) in zip(xs, inst) if m in sp]
    if vals:
        ax.bar([v[0] for v in vals], [v[1] for v in vals], color=OI[4], width=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l, _ in inst], rotation=40, ha="right", rotation_mode="anchor")
    ax.set_ylabel(r"$D_{\mathrm{JS}}$ across Roman personas")
    ax.set_title("(b) B3-SamePolity", loc="left")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out, metadata=META)
    plt.close(fig)


# There is no v3 RQ1 or RQ3 figure. The RQ1 grid of the paper is the v2 grid (the v3 seeded rows drop the truncated
# units and leave most models with too few pairs), and B2 v3 and B3-SamePolity did not run.
# The v2 figures used by the v3 paper are redrawn from the v2 summaries by scripts/make_v2_figures.py (unchanged),
# run into a temporary folder and copied here with the prefix v2_; nothing under paper/v2 is written.
FIGS = [("fig2_rq2_counterfactual.pdf", F_EPI, fig_rq2)]
V2_FIGS = ["fig2_adaptation_and_schema.pdf", "figA1_rq1_decomposition.pdf", "fig1_epistemic_gambles.pdf"]


def import_v2_figures(out_dir):
    import contextlib
    import io
    import shutil
    src_p = os.path.join(ROOT, "scripts", "make_v2_figures.py")
    src = open(src_p).read()
    anchor = 'FIG = os.path.join(ROOT, "paper", "v2", "figures")'
    assert src.count(anchor) == 1
    written = {}
    with tempfile.TemporaryDirectory() as td:
        g = {"__file__": src_p, "__name__": "make_v2_figures_import"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src.replace(anchor, "FIG = %r" % td), src_p, "exec"), g)
        plt.rcParams.update({"svg.hashsalt": "v3"})
        for f in V2_FIGS:
            shutil.copy(os.path.join(td, f), os.path.join(out_dir, "v2_" + f))
            written["v2_" + f] = md5(os.path.join(out_dir, "v2_" + f))
    return written


def build(out_dir, summaries=None):
    os.makedirs(out_dir, exist_ok=True)
    written = {}
    for name, path, fn in FIGS:
        S = summaries[path] if summaries is not None else load(path)
        if S is None:
            continue
        out = os.path.join(out_dir, name)
        fn(S, out)
        written[name] = md5(out)
    if summaries is None:
        written.update(import_v2_figures(out_dir))
        for f in ("fig1_rq1_arms.pdf", "fig3_rq3_memory.pdf"):
            if os.path.exists(os.path.join(out_dir, f)):
                os.remove(os.path.join(out_dir, f))
    man_p = os.path.join(out_dir, "manifest.json")
    man = {}
    man.update(written)
    json.dump(man, open(man_p, "w"), indent=1, sort_keys=True)
    return written


def _synthetic():
    res = {}
    for i, (m, _, _) in enumerate(MODELS):
        arms = {a: {"pooled": {"shift": {"est": 0.05 * j - 0.02 * i, "ci": [0.05 * j - 0.02 * i - 0.1,
                                                                          0.05 * j - 0.02 * i + 0.1]}}}
                for j, (a, _) in enumerate(ARMS)}
        res[m] = {"AF_LP": {"main": {"arms": arms}}}
    epi = {"twins": [{"model": m, "cond": "bare", "fmt": "AF_LP", "delta": 0.1, "ci": [0.0, 0.2]} for m, _, _ in MODELS],
           "persona_facts": [{"model": m, "est": 0.05, "ci": [-0.05, 0.15]} for m, _, _ in MODELS],
           "persona_noname": [{"model": m, "est": -0.02, "ci": [-0.1, 0.06]} for m, _, _ in MODELS],
           "persona_facts_vs_persona": [{"model": m, "est": 0.01, "ci": [-0.03, 0.05]} for m, _, _ in MODELS]}
    inst = [m for m, _, b in MODELS if not b]
    b23 = {"b2": {"table": [{"model": m, "condition": c, "battles_2_to_4_rate": 0.5, "battles_2_to_4_ci": [0.3, 0.7]}
                            for m in inst for c, _, _ in B2_CONDS]},
           "b3": {"same_polity": [{"model": m, "jsd": 0.1} for m in inst]}}
    return {F_B1: {"results": res}, F_EPI: epi, F_B23: b23}


def selftest():
    with tempfile.TemporaryDirectory() as td:
        w = build(td, _synthetic())
        assert sorted(w) == sorted(n for n, _, _ in FIGS), w
        w2 = build(td, _synthetic())
        assert w == w2, "figure output is not deterministic"
    print("SELFTEST OK (%d figures drawn from synthetic summaries, byte-identical on rebuild)" % len(w))
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
    w = build(FIG)
    print("wrote %d figure(s) to paper/v3/figures: %s" % (len(w), ", ".join(sorted(w)) or "none"))
