#!/usr/bin/env python3
"""Builds paper/v5/numbers.tex and paper/v5/tables/ with the paper/v4 builder (scripts/build_v4_numbers.py, run
unchanged into paper/v5), plus the full 744-item probe accounting and plain table labels. No model calls.

Run through scripts/build_paper.sh, or: python3 -B scripts/build_v5_numbers.py [--selftest]

Added macros (prefix v4- like the rest of the builder): pr-{e4b,g12b}-baredenial (answers the checker logged as bare
denials of knowledge), pr-{k}-preleaks (answers that carried a post-272 BC reference before the checker: cut + redo +
redo_cut + fallback_cut + unfixed), pr-{k}-preleaks-pct, pr-{k}-caught (preleaks minus unfixed) and pr-{k}-fold
(preleaks / unfixed, one decimal). The selftest asserts that unchanged + bare_denial + preleaks equals the 744
checked answers for both models.
"""
import json
import os
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_v4_numbers as V  # noqa: E402

OUT = V.P("paper", "v5")
LEAK = ("cut", "redo", "redo_cut", "fallback_cut", "unfixed")
RELABEL = [("Earlier sweep", "Original rows"), ("earlier sweep", "original sweep"),
           ("This version (new rows minus earlier rows)", "Control rows (minus original rows)"),
           ("this version", "the control run"), ("Recognises", "Recognizes"), ("recognises", "recognizes"), ("RQ1 items (B1)", "RQ1 items"), ("\\multicolumn{4}{c}{B3} & B2 &", "\\multicolumn{4}{c}{State replay} & Flank task &")]


def probe_extra(Bs):
    for m, k in (("gemma4:e4b-it-q4_K_M", "e4b"), ("gemma4:12b-it-q4_K_M", "g12b")):
        r = Bs["runs"][m]
        c = r["checker_final_counts"]
        n = r["checker_meta"]["rows"]
        pre = sum(c[f] for f in LEAK)
        assert c["unchanged"] + c["bare_denial"] + pre == n, (m, c, n)
        V.put(f"pr-{k}-baredenial", str(c["bare_denial"]))
        V.put(f"pr-{k}-preleaks", str(pre))
        V.put(f"pr-{k}-preleaks-pct", V.pct(pre, n))
        V.put(f"pr-{k}-caught", str(pre - c["unfixed"]))
        V.put(f"pr-{k}-fold", "%.0f" % (pre / c["unfixed"]))
        V.put(f"pr-{k}-subst", str(n - c["bare_denial"]))
        V.put(f"pr-{k}-unfixed-subst-pct", V.pct(c["unfixed"], n - c["bare_denial"]))


def scan_reader_b():
    """Scanner-flagged audit traces coded in-frame by Reader B (episode_class c), as scan3-flag-inframe for Reader A."""
    import glob
    C = json.load(open(V.P("exp_epistemic", "v3", "audit", "scan_v3.json")))
    rd = {}
    for f in sorted(glob.glob(V.P("exp_epistemic", "v3", "audit", "readers", "reader_B_batch_*.jsonl"))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rd[r["id"]] = r
    fl = [i for i, r in sorted(C["per_id"].items()) if r["lexical_class"] != "in_frame" or r["entity_cues"]]
    V.put("scan-flag-read-b", str(sum(1 for i in fl if i in rd)))
    V.put("scan-flag-inframe-b", str(sum(1 for i in fl if i in rd and rd[i]["episode_class"] == "c")))
    V.put("scan-flag-other-b", str(sum(1 for i in fl if i in rd and rd[i]["episode_class"] != "c")))


def relabel_tables(out):
    tdir = os.path.join(out, "tables")
    for f in sorted(os.listdir(tdir)):
        p = os.path.join(tdir, f)
        x = open(p).read()
        y = x
        for a, b in RELABEL:
            y = y.replace(a, b)
        if y != x:
            open(p, "w").write(y)


def build(out=OUT):
    orig = V.build_probes

    def bp(Bs):
        orig(Bs)
        probe_extra(Bs)
        scan_reader_b()
    V.build_probes = bp
    try:
        n = V.build(out)
    finally:
        V.build_probes = orig
    relabel_tables(out)
    rf_sheet_max(out)
    live_table(out)
    return n


def live_table(out):
    """tables/v5_live_system.tex: Table 1 as two numeric panels. Panel A cites the live macros; panel B copies the
    rows of the generated replay table (tables/v4_replay_arms.tex) and adds the model column."""
    rows = []
    for line in open(os.path.join(out, "tables", "v4_replay_arms.tex")):
        c = [x.strip() for x in line.rstrip().rstrip("\\").split("&")]
        if len(c) == 6 and c[1].isdigit():
            design, model = c[0], "Gemma-4 E4B"
            if " with " in design:
                design, model = design.split(" with ")
            rows.append([design.replace(", code fallback", " + code fallback"), model] + c[1:])
    assert len(rows) == 6, rows
    full = {r[0].split(":")[0]: r[0] for r in rows if ":" in r[0]}
    for r in rows:
        r[0] = full.get(r[0], r[0])
    A = []
    for k, lab in (("a", "Campaign 1"), ("b", "Campaign 2"), ("c", "Campaign 3")):
        A.append(r"%s & 1 & \nm{v4-live-%s-turns} & \nm{v4-live-%s-choices} & \nm{v4-live-%s-wars} & -- & "
                 r"\nm{v4-live-%s-dec-s} \\" % (lab, k, k, k, k))
    A.append(r"Pydna battles & \nm{v4-pydna-n} & -- & \nm{v4-pydna-plans-model} + \nm{v4-pydna-decisions} & -- & "
             r"\nm{v4-pydna-orders} & \nm{v4-pydna-hq-s-min}--\nm{v4-pydna-hq-s-max} \\")
    t = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"\multicolumn{7}{@{}l}{\textit{Panel A. Live runs (Gemma-4 E4B)}} \\",
         r"Mode & Runs & Turns & Model-made & Wars & Unit orders & Median per decision (s) \\", r"\midrule"] + A + [
         r"\midrule", r"\multicolumn{7}{@{}l}{\textit{Panel B. Replayed campaign turns}} \\",
         r"Design & Model & Ruler-turns & Model-made & Wars & Offensive army & Median per call (s) \\", r"\midrule"]
    t += [" & ".join(r) + r" \\" for r in rows]
    t += [r"\bottomrule", r"\end{tabular}", ""]
    open(os.path.join(out, "tables", "v5_live_system.tex"), "w").write("\n".join(t))


def rf_sheet_max(out):
    """v4-rq1-rf-sheet-max: largest long-sheet paired shift among the RF chat models (from the RQ1 RF macros)."""
    import re
    f = os.path.join(out, "numbers.tex")
    x = open(f).read()
    vals = [float(v.replace("$-$", "-")) for v in re.findall(r"\\defNUM\{v2-rq1-rf-[a-z0-9-]+?-sheet\}\{([^}]*)\}", x)]
    assert len(vals) == int(re.search(r"\\defNUM\{v2-rq1-rf-nmodels\}\{(\d+)\}", x).group(1)), vals
    x = re.sub(r"\\defNUM\{v4-rq1-rf-sheet-max\}\{[^}]*\}\n", "", x)
    open(f, "w").write(x + "\\defNUM{v4-rq1-rf-sheet-max}{%.2f}\n" % max(vals))


def selftest():
    V.V4.clear()
    Bs = json.load(open(V.F_BASE))
    V.build_probes(Bs)
    probe_extra(Bs)
    assert V.V4["v4-pr-e4b-preleaks"] == "121" and V.V4["v4-pr-g12b-preleaks"] == "78", V.V4
    assert V.V4["v4-pr-e4b-baredenial"] == "313" and V.V4["v4-pr-e4b-caught"] == "111"
    assert V.V4["v4-pr-e4b-preleaks-pct"] == "16.3" and V.V4["v4-pr-g12b-preleaks-pct"] == "10.5"
    print("SELFTEST OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        selftest()
    else:
        print("TODO macros:", build(), " macros:", len(V.V4))
