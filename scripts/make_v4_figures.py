#!/usr/bin/env python3
"""The v4 B2 figure for Gemma-4 E4B, from exp_agency/v3_b2_b3/summary_v3_b2b3.json and b2_extra_v4.json.
No model calls, no randomness. Same rcParams and palette as scripts/make_v3_figures.py.

  fig_v4_b2_gemma.pdf  (a) counter (win) rate by battle per record condition, exact 95% intervals;
                       (b) battle-5 choices per condition: counter, the cautious lure, other

Run through scripts/build_paper.sh, or: python3 -B scripts/make_v4_figures.py [--selftest]
"""
import json
import os
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_v3_figures as F  # noqa: E402  (sets matplotlib backend and rcParams)

plt = F.plt
ROOT = F.ROOT
FIG = os.path.join(ROOT, "paper", "v4", "figures")
F_B23 = F.F_B23
F_X = os.path.join(ROOT, "exp_agency/v3_b2_b3/b2_extra_v4.json")
MODEL = "gemma4:e4b-it-q4_K_M"


def fig_b2(S, X, out):
    tab = {r["condition"]: r for r in S["b2"]["table"] if r["model"] == MODEL}
    xm = {m["model"]: m for m in X["models"]}[MODEL]["conditions"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.95), gridspec_kw={"width_ratios": [1.45, 1]})
    ax = axes[0]
    for j, (c, lab, col) in enumerate(F.B2_CONDS):
        r = tab.get(c)
        if not r:
            continue
        xs = [n + (j - 1) * 0.1 for n in range(1, 6)]
        ys = [r[f"counter_rate_battle_{n}"] for n in range(1, 6)]
        cis = [r.get(f"counter_rate_battle_{n}_ci") or (y, y) for n, y in zip(range(1, 6), ys)]
        ax.errorbar(xs, ys, yerr=[[y - c_[0] for y, c_ in zip(ys, cis)], [c_[1] - y for y, c_ in zip(ys, cis)]],
                    fmt="-o", color=col, label=lab, capsize=0, elinewidth=0.7, lw=0.9, markersize=3)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Battle")
    ax.set_ylabel("Countered the turned flank")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("(a) Gemma-4 E4B, B2 by battle", loc="left")
    ax.legend(frameon=False, fontsize=6.3, loc="center", bbox_to_anchor=(0.55, 0.45), ncol=1)
    ax = axes[1]
    labs = []
    for j, (c, lab, col) in enumerate(F.B2_CONDS):
        if c not in xm:
            continue
        k = xm[c]["battle_5_kinds"]
        n = sum(k.values())
        parts = [k.get("counter", 0) / n, k.get("cautious", 0) / n]
        parts.append(1 - sum(parts))
        left = 0
        for p, pc, hatch in zip(parts, (F.OI[2], F.OI[0], "0.8"), ("", "", "")):
            ax.barh(j, p, left=left, color=pc, height=0.6, hatch=hatch, lw=0)
            left += p
        labs.append(lab)
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels(labs)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of battle-5 choices")
    ax.set_title("(b) Battle 5", loc="left")
    from matplotlib.patches import Patch
    ax.legend([Patch(color=F.OI[2]), Patch(color=F.OI[0]), Patch(color="0.8")], ["counter", "cautious lure", "other"],
              frameon=False, ncol=3, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.45, 1.42), handlelength=1)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out, metadata=F.META)
    plt.close(fig)


def build(out_dir, S=None, X=None):
    S = S if S is not None else json.load(open(F_B23))
    X = X if X is not None else json.load(open(F_X))
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "fig_v4_b2_gemma.pdf")
    fig_b2(S, X, out)
    man_p = os.path.join(out_dir, "manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {}
    man["fig_v4_b2_gemma.pdf"] = F.md5(out)
    json.dump(man, open(man_p, "w"), indent=1, sort_keys=True)
    return man["fig_v4_b2_gemma.pdf"]


def selftest():
    tab = []
    for c, _, _ in F.B2_CONDS:
        r = {"model": MODEL, "condition": c}
        for n in range(1, 6):
            r[f"counter_rate_battle_{n}"] = 0.2 * n / 1.2
            r[f"counter_rate_battle_{n}_ci"] = [max(0, 0.2 * n / 1.2 - 0.1), min(1, 0.2 * n / 1.2 + 0.1)]
        tab.append(r)
    S = {"b2": {"table": tab}}
    X = {"models": [{"model": MODEL, "conditions": {c: {"battle_5_kinds": {"counter": 10, "cautious": 8, "wait": 6}}
                                                    for c, _, _ in F.B2_CONDS}}]}
    with tempfile.TemporaryDirectory() as td:
        a = build(td, S, X)
        b = build(td, S, X)
        assert a == b, "not deterministic"
    print("SELFTEST OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        selftest()
    else:
        print("wrote fig_v4_b2_gemma.pdf", build(FIG))
