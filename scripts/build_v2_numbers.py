#!/usr/bin/env python3
"""Build paper/v2/numbers.tex and paper/v2/tables/*.tex from the v2 summary JSON files. No model calls.

Run through scripts/build_paper.sh, or: python3 -B scripts/build_v2_numbers.py

Inputs (read only):
  exp_agency/v2_b1/summary_v2_b1.json        (all units: coverage, ruler panel, RF chats)
  exp_agency/v2_b1/summary_v2_b1_core.json   (48 core units per model; produced by analyze_v2_b1.py --unit-set core)
  exp_agency/v2_b1/summary_v2_b1_paired.json (complete level pairs only)
  exp_epistemic/v2/summary_v2_epistemic.json
  exp_epistemic/v2/think_audit_summary.json, think_examples_v2.json (optional; used when present)
  exp_agency/v2_b2_b3/summary_v2_b2b3.json
  exp_agency/summary.json                    (v1 recorded live runs, for continuity)
  v2_pod_spend.jsonl, v2/runs/e_rf__*.jsonl, e_think__*.jsonl (row counts by benchmark for the coverage table)

Rounding: every estimate, interval bound and rate is printed with two decimals using Python's '%.2f' (round half to
even on the binary value), except that an interval bound that would print as 0.00 but is not zero is printed with
three decimals (four if it would still print as 0.000); p-values with three decimals rounded up (ceiling, fp), so a
printed p is never below the true p, and '<0.001' below 0.001; attainable floors and exactly stated bounds print as
many decimals as they need (fpx).
Inference rule: the reported intervals are cluster bootstrap 95% percentile intervals (B2: exact
Clopper-Pearson on decision counts); the primary tests are exact McNemar for paired binary data (B3), exact or
random cluster sign-flip permutation tests for paired continuous contrasts (RQ1 pairs, RQ2 twins and gambles),
level-label permutation within trait strata for RQ1 core between-unit estimates, and the exact character-level
sign test for B2. "-ph" macros are Holm on the primary p within the stated family; bootstrap p ("-pb", "-pboot",
"-phb") and Wilcoxon are secondary. Joint rule (final): an estimate is significant (table star, "-sig", "-sig-count"
and "-pos" macros, prose counts) only when its Holm-adjusted primary p < 0.05 AND its 95% bootstrap interval excludes
zero as printed and at three decimals (jsig). Bold marks the printed interval excluding zero. Test and interval can
disagree; both directions are counted (check-ci-p-*, check-ci-p-disagree). Holm adjustment computed here
(families stated where used) is the standard step-down Holm-Bonferroni on the raw p-values stored in the summaries.
Deterministic: sorted iteration only, no randomness. Writes a manifest with the md5 of every input.
"""
import glob
import hashlib
import json
import math
import os
import sys

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "paper", "v2")
TAB = os.path.join(OUT, "tables")

P = lambda *a: os.path.join(ROOT, *a)
F_ALL = P("exp_agency/v2_b1/summary_v2_b1.json")
F_CORE = P("exp_agency/v2_b1/summary_v2_b1_core.json")
F_PAIR = P("exp_agency/v2_b1/summary_v2_b1_paired.json")
F_EPI = P("exp_epistemic/v2/summary_v2_epistemic.json")
F_AUD = P("exp_epistemic/v2/think_audit_summary.json")
F_EX = P("exp_epistemic/v2/think_examples_v2.json")
F_B23 = P("exp_agency/v2_b2_b3/summary_v2_b2b3.json")
F_V1A = P("exp_agency/summary.json")
F_SPEND = P("v2_pod_spend.jsonl")
# Per-row cache provenance (data/provenance/cache_provenance.json, rule below).
F_PROV = P("paper/v2/cache_provenance.json")

# Ladder order (by parameter count, as in Table 1 of the paper) and macro keys.
MODELS = [
    ("llama3.2:3b", "llama32-3b", "Llama-3.2 3B", "L3.2 3B", False),
    ("gemma4:e4b-it-q4_K_M", "gemma4-e4b", "Gemma-4 E4B", "G4 E4B", False),
    ("hf.co/QuantFactory/Qwen2.5-7B-GGUF:Q4_K_M", "qwen25-7b-base", "Qwen2.5 7B base", "Q2.5 7B base", True),
    ("qwen2.5:7b-instruct-q4_K_M", "qwen25-7b", "Qwen2.5 7B Instr.", "Q2.5 7B", False),
    ("llama3.1:8b-text-q4_K_M", "llama31-8b-base", "Llama-3.1 8B base", "L3.1 8B base", True),
    ("llama3.1:8b-instruct-q4_K_M", "llama31-8b", "Llama-3.1 8B Instr.", "L3.1 8B", False),
    ("deepseek-r1:8b-llama-distill-q4_K_M", "r1-8b", "R1-Distill-Llama 8B", "R1-L 8B", False),
    ("gemma3:12b", "gemma3-12b", "Gemma-3 12B", "G3 12B", False),
    ("qwen2.5:32b-instruct-q4_K_M", "qwen25-32b", "Qwen2.5 32B Instr.", "Q2.5 32B", False),
    ("deepseek-r1:32b", "r1-32b", "R1-Distill-Qwen 32B", "R1-Q 32B", False),
    ("llama3.3:70b-instruct-q4_K_M", "llama33-70b", "Llama-3.3 70B Instr.", "L3.3 70B", False),
    ("deepseek-r1:70b", "r1-70b", "R1-Distill-Llama 70B", "R1-L 70B", False),
]
MK = {m: k for m, k, _, _, _ in MODELS}
MNAME = {m: n for m, _, n, _, _ in MODELS}
BASE = {m for m, _, _, _, b in MODELS if b}
ARMS = [("long_sheet", "sheet", "Long sheet"), ("short_sheet", "short", "Short sheet"),
        ("long_score_echo", "echo", "Score echo"), ("long_single_rule", "rule", "Single rule"),
        ("short_multi_brief", "brief", "Short + brief")]
CONTR = [("dilution", "dil"), ("recency_position", "rec"), ("rule_semantics", "sem"),
         ("multi_trait_interference", "int")]
# Direct contrasts (analyze_v2_b1.CONTRASTS_EXTRA): rule minus long sheet, and the length-netted interference
# kappa(v,iv) - kappa(ii,i). Same estimators, primary tests and Holm scheme (one family per contrast and panel).
CONTR_X = [("rule_minus_sheet", "rs"), ("interference_length_netted", "intn")]
CONTR_ALL = CONTR + CONTR_X

NUM = {}  # key -> string
REPORTED = []  # (label, ci, primary Holm p) for every estimate printed with a test in the paper
VIOL_CHECKED = []  # (label, ci, primary p_holm) for every primary test with an interval (RQ1, RQ2, RQ3)
FACTS = {}  # derived values not stored verbatim in a summary (written to paper/v2/v2_facts.json)


def fact(key, val):
    FACTS[key] = val
    return val


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def f2(x):
    if x is None:
        return "n/a"
    s = "%.2f" % x
    if s in ("-0.00",):
        s = "0.00"
    return s.replace("-", "$-$")


def _p_backed(s):
    # the printed value is recorded in v2_facts.json so that the verifier can back it
    FACTS.setdefault("p_printed", [])
    v = float(s)
    if v not in FACTS["p_printed"]:
        FACTS["p_printed"].append(v)
    return s


def fp(p):
    """p-value with three decimals rounded up (ceiling), so the printed value is never below the true value
    (a float excess under 1e-12 from the Holm products counts as equal); '<0.001' below 0.001."""
    if p is None:
        return "n/a"
    if p < 0.001:
        return "$<$0.001"
    s = "%.3f" % p
    if float(s) < p - 1e-12:
        s = "%.3f" % ((math.floor(p * 1000 + 1e-9) + 1) / 1000.0)
    assert float(s) >= p - 1e-12, (p, s)
    return _p_backed(s)


def fpx(p):
    """p-value with as many decimals (3 to 6) as it needs so that the printed value is not below the true value:
    used for attainable floors and bounds that the prose states exactly."""
    if p is None:
        return "n/a"
    for d in (3, 4, 5, 6):
        s = "%.*f" % (d, p)
        if float(s) >= p - 1e-12:
            return _p_backed(s)
    s = "%.6f" % ((math.floor(p * 1e6 + 1e-6) + 1) / 1e6)
    return _p_backed(s)


def fi(x):
    return "{:,}".format(int(x)).replace(",", "{,}")


def put(key, val):
    if key in NUM and NUM[key] != val:
        raise SystemExit(f"conflicting value for {key}: {NUM[key]} vs {val}")
    NUM[key] = val


def fb(x):
    """Interval bound: two decimals; three (or four) when two decimals would print a nonzero bound as 0.00."""
    if x is None:
        return "n/a"
    s = "%.2f" % x
    if s in ("0.00", "-0.00") and x != 0:
        s = "%.3f" % x
        if s in ("0.000", "-0.000"):
            s = "%.4f" % x
    if s in ("-0.00",):
        s = "0.00"
    return s.replace("-", "$-$")


def printed(x):
    return None if x is None else float(fb(x).replace("$-$", "-"))


def put_est(key, est, ci):
    put(key, f2(est))
    put(key + "-lo", fb(ci[0] if ci else None))
    put(key + "-hi", fb(ci[1] if ci else None))
    put(key + "-ci", "[%s, %s]" % (fb(ci[0] if ci else None), fb(ci[1] if ci else None)))


def holm(ps):
    """Holm step-down on a list (None kept as None)."""
    idx = [i for i, p in enumerate(ps) if p is not None]
    m = len(idx)
    order = sorted(idx, key=lambda i: (ps[i], i))
    adj = [None] * len(ps)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    FACTS.setdefault("holm_adjusted_p", []).extend(round(a, 6) for a in adj if a is not None)
    return adj


def ci_str(ci):
    return "[%s, %s]" % (fb(ci[0]), fb(ci[1])) if ci and ci[0] is not None else "[n/a]"


def excl0(ci):
    """The interval as printed excludes zero."""
    return ci is not None and ci[0] is not None and (printed(ci[0]) > 0 or printed(ci[1]) < 0)


def incl0_3dec(ci):
    """The interval includes zero at three-decimal precision (the violation test)."""
    return ci is not None and ci[0] is not None and round(ci[0], 3) <= 0 <= round(ci[1], 3)


def excl0j(ci):
    """The interval excludes zero both as printed and at three-decimal precision."""
    return excl0(ci) and not incl0_3dec(ci)


def jsig(ci, ph):
    """Joint rule: Holm-adjusted primary p < 0.05 and the 95% bootstrap interval excludes zero (excl0j).
    An estimate without an interval is never called significant."""
    return ph is not None and ph < 0.05 and excl0j(ci)


STAR_BOLD = {"stars": 0, "star_without_bold": []}


def mark(e, ci, ph, where):
    """Bold when the printed interval excludes zero; star under the joint rule (jsig), so a star is always bold."""
    bold = excl0(ci)
    star = jsig(ci, ph)
    if star:
        STAR_BOLD["stars"] += 1
        if not bold:
            STAR_BOLD["star_without_bold"].append(where)
    return ("\\textbf{" + e + "}" if bold else e) + ("\\sigs{}" if star else "")


# ------------------------------------------------------------------ load
for f in (F_ALL, F_CORE, F_PAIR, F_EPI, F_B23, F_V1A, F_SPEND, F_PROV):
    if not os.path.exists(f):
        raise SystemExit("missing input " + f)
ALL = json.load(open(F_ALL))
CORE = json.load(open(F_CORE))
PAIR = json.load(open(F_PAIR))
EPI = json.load(open(F_EPI))
B23 = json.load(open(F_B23))
V1A = json.load(open(F_V1A))
HAVE_AUDIT = os.path.exists(F_AUD) and os.path.exists(F_EX)
inputs = [F_ALL, F_CORE, F_PAIR, F_EPI, F_B23, F_V1A, F_SPEND, F_PROV] + ([F_AUD, F_EX] if HAVE_AUDIT else [])

# Sheet lengths ("words" field of exp_agency/v2_b1/sheets.json), split by panel (main: generated characters;
# rulers: char_id "ruler-*") and kind (long/short). Means are over all sheet variants (one per character, trait and
# level) and print as integers; ranges are min and max.
F_SHEETS = P("exp_agency/v2_b1/sheets.json")
inputs.append(F_SHEETS)
_SH = json.load(open(F_SHEETS))
for _pk, _isr in (("main", False), ("rul", True)):
    for _kind in ("long", "short"):
        _w = [v["words"] for _, v in sorted(_SH.items()) if v["kind"] == _kind and v["char_id"].startswith("ruler-") == _isr]
        assert _w, (_pk, _kind)
        put(f"sheet-words-{_pk}-{_kind}-mean", fi(round(sum(_w) / len(_w))))
        put(f"sheet-words-{_pk}-{_kind}-min", fi(min(_w)))
        put(f"sheet-words-{_pk}-{_kind}-max", fi(max(_w)))
        put(f"sheet-words-{_pk}-{_kind}-n", str(len(_w)))
put("sheet-words-example-long", str(_SH["carthaginian-0007__patience_2__long"]["words"]))
# Overall long-sheet range (ruler and main panels), rounded to the nearest hundred words for running text
_wl = [v["words"] for v in _SH.values() if v["kind"] == "long"]
put("sheet-words-long-min-r100", fi(int(round(min(_wl), -2))))
put("sheet-words-long-max-r100", fi(int(round(max(_wl), -2))))


def b1block(S, m, panel, fmt="AF_LP"):
    b = S["results"].get(m, {}).get(fmt, {}).get(panel)
    return b if b and "arms" in b else None


def _prose_name(m):
    """Model name for running text: 'Instr.' is dropped unless a base model of the same name is in the ladder."""
    n = MNAME[m]
    if n.endswith(" Instr."):
        stem = n[: -len(" Instr.")]
        return stem + " Instruct" if any(MNAME[b] == stem + " base" for b in BASE) else stem
    return n


def _and_list(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


# ------------------------------------------------------------------ RQ1
rq1_rows = []
for m, k, name, short, isbase in MODELS:
    core = b1block(CORE, m, "main")
    assert core is not None, m
    pooled = core["arms"]["long_sheet"]["pooled"]
    su = pooled["shift_between_units"]  # Delta_between (core between-unit estimator, M12)
    put(f"rq1-core-n9-{k}", str(su["n9"]))
    put(f"rq1-core-n2-{k}", str(su["n2"]))
    put(f"rq1-core-pairs-{k}", str(pooled["n_level_pairs"]))  # complete level pairs (any target status)
    put(f"rq1-core-ntargetpairs-{k}", str(pooled["shift"]["n"]))  # level pairs with a target option
    row = {"m": m}
    for arm, ak, _ in ARMS:
        s = core["arms"][arm]["pooled"]["shift_between_units"]
        put_est(f"rq1-core-{k}-{ak}", s["est"], s["ci"])
        # primary test: level-label permutation within trait strata (p_perm), Holm across all 12 models within the
        # arm; the two-way cluster bootstrap p is secondary (-pboot)
        put(f"rq1-core-{k}-{ak}-p", fp(s.get("p_perm")))
        put(f"rq1-core-{k}-{ak}-pboot", fp(s.get("p_boot")))
        put(f"rq1-core-{k}-{ak}-ph", fp(s.get("p_holm")))
        REPORTED.append((f"core {m} {ak}", s["ci"], s.get("p_holm")))
        row[ak] = s
    # arm contrasts on the core units (between_units: unit-level arm difference, level-9 mean minus level-2 mean).
    # -p: cluster bootstrap p; -ph: Holm across all 12 models within the contrast (primary); -phm: Holm over the
    # model's four contrasts (secondary).
    for c, ck in CONTR_ALL:
        u = core["contrasts_shift"][c]["unpaired_levels"]
        put_est(f"rq1-core-{k}-c{ck}", u["estimate"]["est"], u["estimate"]["ci"])
        put(f"rq1-core-{k}-c{ck}-p", fp(u["p_raw"]))
        put(f"rq1-core-{k}-c{ck}-ph", fp(u["p_holm"]))
        put(f"rq1-core-{k}-c{ck}-phm", fp(u.get("p_holm_within_model")))
        REPORTED.append((f"core {m} c{ck}", u["estimate"]["ci"], u["p_holm"]))
        row["c" + ck] = (u["estimate"], u["p_holm"])
    rq1_rows.append(row)

# Paired main-panel estimates (complete level pairs; summary_v2_b1_paired.json) where >= 10 pairs.
paired_models = []
for m, k, name, short, isbase in MODELS:
    b = b1block(PAIR, m, "main")
    if not b:
        continue
    npairs = b["arms"]["long_sheet"]["pooled"]["n_level_pairs"]
    put(f"rq1-pair-npairs-{k}", str(npairs))
    nshift = b["arms"]["long_sheet"]["pooled"]["shift"]["n"]
    put(f"rq1-pair-ntarget-{k}", str(nshift))
    for arm, ak, _ in ARMS:
        s = b["arms"][arm]["pooled"]["shift"]
        put_est(f"rq1-pair-{k}-{ak}", s["est"], s["ci"])
        put(f"rq1-pair-{k}-{ak}-p", fp(s.get("wilcoxon", {}).get("p")))  # level-pair Wilcoxon (secondary)
        put(f"rq1-pair-{k}-{ak}-pb", fp(s.get("p_boot")))  # cluster bootstrap p (secondary)
        put(f"rq1-pair-{k}-{ak}-pp", fp(s.get("p_perm")))  # sign-flip permutation p (primary)
        put(f"rq1-pair-{k}-{ak}-pbh", fp(s.get("p_holm")))  # Holm on p_perm across models within the arm
        dt = b["arms"][arm]["pooled"]["dtv_paired"]
        put_est(f"rq1-pair-{k}-{ak}-dtv", dt["est"], dt["ci"])
    for c, ck in CONTR_ALL:
        x = b["contrasts_shift"][c]
        put_est(f"rq1-pair-{k}-c{ck}", x["estimate"]["est"], x["estimate"]["ci"])
        put(f"rq1-pair-{k}-c{ck}-p", fp(x.get("p_raw")))  # sign-flip permutation p (primary)
        put(f"rq1-pair-{k}-c{ck}-pboot", fp(x.get("p_boot")))
        put(f"rq1-pair-{k}-c{ck}-ph", fp(x.get("p_holm")))
        put(f"rq1-pair-{k}-c{ck}-phm", fp(x.get("p_holm_within_model")))
        put(f"rq1-pair-{k}-c{ck}-pw", fp(x["wilcoxon"]["p"]))
        put(f"rq1-pair-{k}-c{ck}-n", str(x["estimate"]["n"]))
    if npairs >= 10:
        paired_models.append(m)
        for arm, ak, _ in ARMS:
            s = b["arms"][arm]["pooled"]["shift"]
            REPORTED.append((f"pair {m} {ak}", s["ci"], s.get("p_holm")))
        for c, ck in CONTR_ALL:
            x = b["contrasts_shift"][c]
            REPORTED.append((f"pair {m} c{ck}", x["estimate"]["ci"], x.get("p_holm")))

# Models with at least ten main-panel complete level pairs (paired_models), and the rest, whose few
# incidental pairs leave only the core units.
put("rq1-n-pairmodels", str(len(paired_models)))
put("rq1-n-coreonly-models", str(len(MODELS) - len(paired_models)))
_inc = [b1block(PAIR, m, "main")["arms"]["long_sheet"]["pooled"]["n_level_pairs"] for m, k, *_ in MODELS
        if m not in paired_models and b1block(PAIR, m, "main")]
put("rq1-coreonly-npairs-max", str(max(_inc)) if _inc else "0")

# Ruler panel (paired by construction), from summary_v2_b1.json. Clustered on scenarios only (4 characters).
ruler_models = []
RUL_BYCHAR = {}
for m, k, name, short, isbase in MODELS:
    b = b1block(ALL, m, "rulers")
    if not b:
        continue
    ruler_models.append(m)
    put(f"rq1-rul-npairs-{k}", str(b["arms"]["long_sheet"]["pooled"]["n_level_pairs"]))
    put(f"rq1-rul-ntarget-{k}", str(b["arms"]["long_sheet"]["pooled"]["shift"]["n"]))
    RUL_BYCHAR[m] = b["arms"]["long_sheet"]["pooled"]["shift"].get("n_by_char", {})
    for ch, nn in RUL_BYCHAR[m].items():
        put(f"rq1-rul-ntarget-{k}-{ch.replace('ruler-', '')}", str(nn))
    for arm, ak, _ in ARMS:
        s = b["arms"][arm]["pooled"]["shift"]
        put_est(f"rq1-rul-{k}-{ak}", s["est"], s["ci"])
        put(f"rq1-rul-{k}-{ak}-p", fp(s.get("wilcoxon", {}).get("p")))  # level-pair Wilcoxon (secondary)
        put(f"rq1-rul-{k}-{ak}-pb", fp(s.get("p_boot")))
        put(f"rq1-rul-{k}-{ak}-pp", fp(s.get("p_perm")))
        put(f"rq1-rul-{k}-{ak}-pbh", fp(s.get("p_holm")))
        REPORTED.append((f"rul {m} {ak}", s["ci"], s.get("p_holm")))
    for c, ck in CONTR_ALL:
        x = b["contrasts_shift"][c]
        put_est(f"rq1-rul-{k}-c{ck}", x["estimate"]["est"], x["estimate"]["ci"])
        put(f"rq1-rul-{k}-c{ck}-p", fp(x.get("p_raw")))
        put(f"rq1-rul-{k}-c{ck}-pboot", fp(x.get("p_boot")))
        REPORTED.append((f"rul {m} c{ck}", x["estimate"]["ci"], x.get("p_holm")))
        put(f"rq1-rul-{k}-c{ck}-n", str(x["estimate"]["n"]))
        put(f"rq1-rul-{k}-c{ck}-ph", fp(x.get("p_holm")))
        put(f"rq1-rul-{k}-c{ck}-phm", fp(x.get("p_holm_within_model")))
        put(f"rq1-rul-{k}-c{ck}-pw", fp(x["wilcoxon"]["p"]))
put("rq1-rul-nmodels", str(len(ruler_models)))
_bc = ALL["meta"]["bootstrap_clusters"]
put("rq1-rul-nchars", str(_bc["rulers"]["characters"]))
put("rq1-rul-nscen", str(_bc["rulers"]["scenarios"]))
put("rq1-main-nchars", str(_bc["main"]["characters"]))
put("rq1-main-nscen", str(_bc["main"]["scenarios"]))
# per-ruler target-pair counts: identical across ruler models? then one macro per ruler character
_uniq = {json.dumps(v, sort_keys=True) for v in RUL_BYCHAR.values()}
if len(_uniq) == 1:
    for ch, nn in sorted(next(iter(RUL_BYCHAR.values())).items()):
        put(f"rq1-rul-ntarget-{ch.replace('ruler-', '')}", str(nn))
    put("rq1-rul-ntarget-bychar", "/".join(str(nn) for _, nn in sorted(next(iter(RUL_BYCHAR.values())).items())))
put("rq1-rul-ntarget-min", str(min(sum(v.values()) for v in RUL_BYCHAR.values())))
put("rq1-rul-ntarget-max", str(max(sum(v.values()) for v in RUL_BYCHAR.values())))

# Sign-flip clusters actually entering the RQ1 paired tests: only scenarios that hold target pairs
# (perm_clusters of the pooled shift; identical across arms within a model and panel). A test on n clusters
# enumerates 2^n flips, so its smallest attainable raw p is 2/2^n.
def _nclust(S, m, panel):
    b = b1block(S, m, panel)
    vals = {b["arms"][arm]["pooled"]["shift"].get("perm_clusters") for arm, _, _ in ARMS}
    assert len(vals) == 1 and None not in vals, (m, panel, vals)
    return vals.pop()


_pc_main = {m: _nclust(PAIR, m, "main") for m in paired_models}
for m in paired_models:
    put(f"rq1-pair-nclust-{MK[m]}", str(_pc_main[m]))
put("rq1-pair-nclust-min", str(min(_pc_main.values())))
put("rq1-pair-nclust-max", str(max(_pc_main.values())))
_m70 = [m for m in paired_models if MK[m] in ("llama33-70b", "r1-70b")]
assert len(_m70) == 2 and len({_pc_main[m] for m in _m70}) == 1, _m70
_n70 = _pc_main[_m70[0]]
put("rq1-pair-nclust-70b", str(_n70))
put("rq1-pair-nflips-70b", str(2 ** _n70))
put("rq1-pair-pfloor-70b", fpx(2.0 / 2 ** _n70))
put("rq1-pair-pfloor-70b-frac", f"2/{2 ** _n70}")
_mid = [m for m in paired_models if m not in _m70 and MK[m] != "qwen25-7b"]
put("rq1-pair-nclust-other-min", str(min(_pc_main[m] for m in _mid)))
put("rq1-pair-nclust-other-max", str(max(_pc_main[m] for m in _mid)))
_pc_rul = {m: _nclust(ALL, m, "rulers") for m in ruler_models}
for m in ruler_models:
    put(f"rq1-rul-nclust-{MK[m]}", str(_pc_rul[m]))
put("rq1-rul-nclust-min", str(min(_pc_rul.values())))
put("rq1-rul-nclust-max", str(max(_pc_rul.values())))
assert min(_pc_rul.values()) == max(_pc_rul.values()), _pc_rul
put("rq1-rul-nclust", str(min(_pc_rul.values())))
assert max(list(_pc_main.values()) + list(_pc_rul.values())) <= 20  # every flip enumerated

# RF chats (summary_v2_b1.json, main panel, complete pairs).
for m, k, name, short, isbase in MODELS:
    b = b1block(ALL, m, "main", "RF_CHAT")
    if not b:
        continue
    put(f"rq1-rf-npairs-{k}", str(b["arms"]["long_sheet"]["pooled"]["n_level_pairs"]))
    for arm, ak, _ in ARMS:
        s = b["arms"][arm]["pooled"]["shift"]
        put_est(f"rq1-rf-{k}-{ak}", s["est"], s["ci"])
        put(f"rq1-rf-{k}-{ak}-n", str(s["n"]))
    dg = b["diagnostics"]
    for kk in sorted(dg):
        if kk.startswith("parse") and isinstance(dg[kk], (int, float)):
            put(f"rq1-rf-{k}-{kk.replace('_', '')}", f2(dg[kk]) if isinstance(dg[kk], float) else str(dg[kk]))
_rfn = {m: b1block(ALL, m, "main", "RF_CHAT")["arms"]["long_sheet"]["pooled"]["shift"]["n"]
        for m, *_ in MODELS if b1block(ALL, m, "main", "RF_CHAT")}
put("rq1-rf-nmodels", str(len(_rfn)))
put("rq1-rf-ntarget-max", str(max(_rfn.values())))
put("rq1-rf-ntarget-max-count", str(sum(1 for v in _rfn.values() if v == max(_rfn.values()))))

# Derived pattern counts (core table), every count stated in prose comes from here.
# The 70B models' core units are their complete main-panel level pairs, so their core estimates repeat
# the paired estimates (Table rq1_paired). They are left out of the core Holm families (analyze_v2_b1.py) and of every
# core count; the core tables show them greyed, without stars.
CORE_DUP = {m for m, *_ in MODELS if "70b" in m}
rq1_rows_all = rq1_rows
rq1_rows = [r for r in rq1_rows_all if r["m"] not in CORE_DUP]
for _r in rq1_rows_all:
    if _r["m"] in CORE_DUP:
        assert all(_r[ak].get("p_holm") is None for _, ak, _ in ARMS), _r["m"]
put("rq1-core-ntested", str(len(rq1_rows)))
put("rq1-core-ndup", str(len(CORE_DUP)))
inst = [r for r in rq1_rows if r["m"] not in BASE]
def est(r, ak):
    return r[ak]["est"]
put("rq1-n-instruct", str(len(inst)))
put("rq1-core-sheet-ci0-count", str(sum(1 for r in rq1_rows if r["sheet"]["ci"][0] <= 0 <= r["sheet"]["ci"][1])))
put("rq1-core-short-ci0-count", str(sum(1 for r in rq1_rows if r["short"]["ci"][0] <= 0 <= r["short"]["ci"][1])))
put("rq1-core-rule-pos-count", str(sum(1 for r in inst if jsig(r["rule"]["ci"], r["rule"].get("p_holm")) and r["rule"]["est"] > 0)))
put("rq1-core-echo-pos-count", str(sum(1 for r in inst if jsig(r["echo"]["ci"], r["echo"].get("p_holm")) and r["echo"]["est"] > 0)))
put("rq1-core-echo-gt-rule-count", str(sum(1 for r in inst if est(r, "echo") > est(r, "rule"))))
put("rq1-core-rec-sig-count", str(sum(1 for r in inst if jsig(r["crec"][0]["ci"], r["crec"][1]))))
for _ck in ("cdil", "crec", "csem", "cint", "crs", "cintn"):
    put(f"rq1-core-{_ck}-sig-count", str(sum(1 for r in rq1_rows if jsig(r[_ck][0]["ci"], r[_ck][1]))))
    put(f"rq1-core-{_ck}-testsig-count", str(sum(1 for r in rq1_rows if r[_ck][1] is not None and r[_ck][1] < 0.05)))
    put(f"rq1-core-{_ck}-ci-excl0-count", str(sum(1 for r in rq1_rows if r[_ck][0]["ci"][0] is not None
                                                  and (r[_ck][0]["ci"][0] > 0 or r[_ck][0]["ci"][1] < 0))))
for _arm, _ak, _ in ARMS:
    put(f"rq1-core-{_ak}-sig-count", str(sum(1 for r in rq1_rows if jsig(r[_ak]["ci"], r[_ak].get("p_holm")))))
    put(f"rq1-core-{_ak}-inst-sig-count", str(sum(1 for r in inst if jsig(r[_ak]["ci"], r[_ak].get("p_holm")))))
    # raw test-only count (Holm p < 0.05 regardless of the interval), for the disagreement statements
    put(f"rq1-core-{_ak}-testsig-count", str(sum(1 for r in rq1_rows if r[_ak].get("p_holm") is not None
                                                 and r[_ak]["p_holm"] < 0.05)))
put("rq1-core-sheet-min", f2(min(est(r, "sheet") for r in rq1_rows)))
put("rq1-core-sheet-max", f2(max(est(r, "sheet") for r in rq1_rows)))
put("rq1-core-short-max", f2(max(est(r, "short") for r in rq1_rows)))
put("rq1-core-rule-inst-min", f2(min(est(r, "rule") for r in inst)))
put("rq1-core-rule-inst-max", f2(max(est(r, "rule") for r in inst)))
put("rq1-core-echo-inst-min", f2(min(est(r, "echo") for r in inst)))
put("rq1-core-echo-inst-max", f2(max(est(r, "echo") for r in inst)))
# paired long-sheet range across main-panel pairs (>=10 pairs) and ruler panel
pv = [PAIR["results"][m]["AF_LP"]["main"]["arms"]["long_sheet"]["pooled"]["shift"]["est"] for m in paired_models]
rv = [ALL["results"][m]["AF_LP"]["rulers"]["arms"]["long_sheet"]["pooled"]["shift"]["est"] for m in ruler_models]
put("rq1-paired-sheet-min", f2(min(pv + rv)))
put("rq1-paired-sheet-max", f2(max(pv + rv)))
# Largest upper interval limit over the same paired long-sheet rows.
_phi = [PAIR["results"][m]["AF_LP"]["main"]["arms"]["long_sheet"]["pooled"]["shift"]["ci"][1] for m in paired_models] + \
       [ALL["results"][m]["AF_LP"]["rulers"]["arms"]["long_sheet"]["pooled"]["shift"]["ci"][1] for m in ruler_models]
put("rq1-paired-sheet-hi-max", fb(max(_phi)))
# Long-sheet evidence by coverage, with no threshold. Main-panel paired upper limits for the models with
# >= 10 main-panel pairs (primary), ruler-panel paired upper limits for the models with ruler pairs (supporting), and
# the models with neither, which have only core units (between-unit intervals).
_main_hi = [PAIR["results"][m]["AF_LP"]["main"]["arms"]["long_sheet"]["pooled"]["shift"]["ci"][1] for m in paired_models]
_rul_hi = [ALL["results"][m]["AF_LP"]["rulers"]["arms"]["long_sheet"]["pooled"]["shift"]["ci"][1] for m in ruler_models]
put("rq1-sheet-main-n", str(len(paired_models)))
put("rq1-sheet-main-hi-max", fb(max(_main_hi)))
put("rq1-sheet-rul-n", str(len(ruler_models)))
put("rq1-sheet-rul-hi-max", fb(max(_rul_hi)))
# Models with both main-panel (>= 10) and ruler pairs, so the abstract can state the overlap.
put("rq1-sheet-both-n", str(len(set(paired_models) & set(ruler_models))))
_coreonly = [m for m, *_ in MODELS if m not in paired_models and m not in ruler_models]
_co_rows = [r for r in rq1_rows if r["m"] in _coreonly]
assert len(_co_rows) == len(_coreonly) and _coreonly
put("rq1-sheet-coreonly-n", str(len(_coreonly)))
# Low-pair models (fewer than ten main-panel pairs) that still have ruler-panel pairs.
_lowpair_rul = [m for m, *_ in MODELS if m not in paired_models and m in ruler_models]
assert len(_lowpair_rul) + len(_coreonly) == len(MODELS) - len(paired_models)
put("rq1-lowpair-rul-n", str(len(_lowpair_rul)))
put("rq1-lowpair-rul-names", _and_list([_prose_name(m) for m in _lowpair_rul]))
put("rq1-sheet-coreonly-names", _and_list([_prose_name(m) for m in _coreonly]))
put("rq1-sheet-coreonly-min", f2(min(r["sheet"]["est"] for r in _co_rows)))
put("rq1-sheet-coreonly-max", f2(max(r["sheet"]["est"] for r in _co_rows)))
put("rq1-sheet-coreonly-hi-min", fb(min(r["sheet"]["ci"][1] for r in _co_rows)))
put("rq1-sheet-coreonly-hi-max", fb(max(r["sheet"]["ci"][1] for r in _co_rows)))
FACTS["rq1_sheet_coverage"] = {"main_panel": paired_models, "ruler_panel": ruler_models, "core_only": _coreonly}
# The "core only" models have no within-unit AF-LP evidence, but a core-only model may still have
# complete rationale-first level pairs (Table rq1rf). Name it and its long-sheet estimate so the prose says "AF-LP".
_co_rf = [m for m in _coreonly if b1block(ALL, m, "main", "RF_CHAT")]
assert len(_co_rf) == 1, _co_rf
_co_rf_b = b1block(ALL, _co_rf[0], "main", "RF_CHAT")["arms"]["long_sheet"]["pooled"]
put("rq1-sheet-coreonly-rf-name", _prose_name(_co_rf[0]))
put("rq1-sheet-coreonly-rf-npairs", str(_co_rf_b["n_level_pairs"]))
put_est("rq1-sheet-coreonly-rf-sheet", _co_rf_b["shift"]["est"], _co_rf_b["shift"]["ci"])
# complete level pairs inside the 48-unit core set of each model below 70B (the core estimator is between units)
put("rq1-core-pairs-max-sub70", str(max(int(NUM["rq1-core-pairs-" + k]) for m, k, *_ in MODELS if m not in CORE_DUP)))
put("rq1-rul-sheet-max", f2(max(rv)))
put("rq1-rul-sheet-min", f2(min(rv)))
put("rq1-n-paired-models", str(len(paired_models)))
# Counts over the rows of the paired table (tables/rq1_paired.tex): main-panel pairs (>= 10 pairs) and ruler panel.
# Joint rule: "sig" = Holm p < 0.05 and interval excluding zero (jsig); "pos" = jsig with a positive estimate;
# "ciabove" = printed interval above zero (the bold cells, regardless of the test).
_pt_rows = [(m, PAIR["results"][m]["AF_LP"]["main"]) for m in paired_models] + \
           [(m, ALL["results"][m]["AF_LP"]["rulers"]) for m in ruler_models]
_pt_inst = [(m, b) for m, b in _pt_rows if m not in BASE]
_pt_base = [(m, b) for m, b in _pt_rows if m in BASE]
put("rq1-pt-nrows", str(len(_pt_rows)))
put("rq1-pt-inst-nrows", str(len(_pt_inst)))
put("rq1-pt-base-nrows", str(len(_pt_base)))
put("rq1-pt-nmodels", str(len({m for m, _ in _pt_rows})))
# Instruct/distill paired rows whose brief estimate lies below the single-rule estimate
put("rq1-pt-inst-brief-below-rule", str(sum(1 for m, b in _pt_inst if b["arms"]["short_multi_brief"]["pooled"]["shift"]["est"]
                                            < b["arms"]["long_single_rule"]["pooled"]["shift"]["est"])))
put("rq1-pt-inst-nmodels", str(len({m for m, _ in _pt_inst})))
for _arm, _ak, _ in ARMS:
    _sh = lambda b: b["arms"][_arm]["pooled"]["shift"]
    put(f"rq1-pt-inst-{_ak}-pos", str(sum(1 for m, b in _pt_inst if jsig(_sh(b)["ci"], _sh(b).get("p_holm"))
                                          and _sh(b)["est"] > 0)))
    put(f"rq1-pt-inst-{_ak}-ciabove", str(sum(1 for m, b in _pt_inst if excl0(_sh(b)["ci"]) and _sh(b)["est"] > 0)))
    put(f"rq1-pt-inst-{_ak}-sig", str(sum(1 for m, b in _pt_inst if jsig(_sh(b)["ci"], _sh(b).get("p_holm")))))
    put(f"rq1-pt-base-{_ak}-pos", str(sum(1 for m, b in _pt_base if jsig(_sh(b)["ci"], _sh(b).get("p_holm"))
                                          and _sh(b)["est"] > 0)))
    put(f"rq1-pt-base-{_ak}-ciabove", str(sum(1 for m, b in _pt_base if excl0(_sh(b)["ci"]) and _sh(b)["est"] > 0)))
    put(f"rq1-pt-base-{_ak}-max", f2(max(_sh(b)["est"] for m, b in _pt_base)))
    put(f"rq1-pt-inst-{_ak}-min", f2(min(_sh(b)["est"] for m, b in _pt_inst)))
    put(f"rq1-pt-inst-{_ak}-max", f2(max(_sh(b)["est"] for m, b in _pt_inst)))
    put(f"rq1-pt-{_ak}-sig", str(sum(1 for m, b in _pt_rows if jsig(_sh(b)["ci"], _sh(b).get("p_holm")))))
    # Range over the significant instruct/distill rows only (joint rule, positive)
    _sgv = [_sh(b)["est"] for m, b in _pt_inst if jsig(_sh(b)["ci"], _sh(b).get("p_holm")) and _sh(b)["est"] > 0]
    put(f"rq1-pt-inst-{_ak}-sigpos-min", f2(min(_sgv)) if _sgv else "n/a")
    put(f"rq1-pt-inst-{_ak}-sigpos-max", f2(max(_sgv)) if _sgv else "n/a")
    # split by panel: main-panel pairs (primary) vs ruler pairs (supporting; 4 shared characters)
    for _pl, _rows in (("main", [(m, PAIR["results"][m]["AF_LP"]["main"]) for m in paired_models]),
                       ("rul", [(m, ALL["results"][m]["AF_LP"]["rulers"]) for m in ruler_models])):
        for _sub, _rr in (("", _rows), ("inst-", [(m, b) for m, b in _rows if m not in BASE])):
            put(f"rq1-pt-{_pl}-{_sub}{_ak}-sig", str(sum(1 for m, b in _rr if jsig(_sh(b)["ci"], _sh(b).get("p_holm")))))
            put(f"rq1-pt-{_pl}-{_sub}{_ak}-pos", str(sum(1 for m, b in _rr if jsig(_sh(b)["ci"], _sh(b).get("p_holm"))
                                                         and _sh(b)["est"] > 0)))
            put(f"rq1-pt-{_pl}-{_sub}{_ak}-ciabove", str(sum(1 for m, b in _rr if excl0(_sh(b)["ci"])
                                                             and _sh(b)["est"] > 0)))
            # disagreements: test passes but the interval reaches zero / interval excludes zero but the test fails
            put(f"rq1-pt-{_pl}-{_sub}{_ak}-sigci0", str(sum(1 for m, b in _rr if _sh(b).get("p_holm") is not None
                                                            and _sh(b)["p_holm"] < 0.05 and not excl0j(_sh(b)["ci"]))))
            put(f"rq1-pt-{_pl}-{_sub}{_ak}-posns", str(sum(1 for m, b in _rr if excl0j(_sh(b)["ci"]) and
                                                           (_sh(b).get("p_holm") is None or _sh(b)["p_holm"] >= 0.05))))
        put(f"rq1-pt-{_pl}-nrows", str(len(_rows)))
        put(f"rq1-pt-{_pl}-inst-nrows", str(len([1 for m, b in _rows if m not in BASE])))
# base models, arms without rule text (long sheet, short sheet, score echo)
_oth = [(m, pl_, b["arms"][a]["pooled"]["shift"]) for pl_, rows_ in
        (("main", [(m, PAIR["results"][m]["AF_LP"]["main"]) for m in paired_models]),
         ("rul", [(m, ALL["results"][m]["AF_LP"]["rulers"]) for m in ruler_models]))
        for m, b in rows_ if m in BASE for a in ("long_sheet", "short_sheet", "long_score_echo")]
put("rq1-pt-base-other-n", str(len(_oth)))
put("rq1-pt-base-other-max", f2(max(x["est"] for _, _, x in _oth)))
put("rq1-pt-base-other-sig", str(sum(1 for _, _, x in _oth if jsig(x["ci"], x.get("p_holm")))))
put("rq1-pt-base-other-main-sig", str(sum(1 for _, pl_, x in _oth if pl_ == "main" and jsig(x["ci"], x.get("p_holm")))))
put("rq1-pt-base-other-sigci0", str(sum(1 for _, _, x in _oth if x.get("p_holm") is not None and x["p_holm"] < 0.05
                                        and not excl0j(x["ci"]))))
for _pl, _rows in (("pair", [(m, PAIR["results"][m]["AF_LP"]["main"]) for m in paired_models]),
                   ("rul", [(m, ALL["results"][m]["AF_LP"]["rulers"]) for m in ruler_models])):
    for _c, _ck in CONTR_ALL:
        _xs = [b["contrasts_shift"][_c] for m, b in _rows]
        _xi = [b["contrasts_shift"][_c] for m, b in _rows if m not in BASE]
        put(f"rq1-{_pl}-c{_ck}-n", str(len(_xs)))
        put(f"rq1-{_pl}-c{_ck}-inst-n", str(len(_xi)))
        put(f"rq1-{_pl}-c{_ck}-pos-count", str(sum(1 for x in _xs if jsig(x["estimate"]["ci"], x.get("p_holm"))
                                                   and x["estimate"]["est"] > 0)))
        put(f"rq1-{_pl}-c{_ck}-neg-count", str(sum(1 for x in _xs if jsig(x["estimate"]["ci"], x.get("p_holm"))
                                                   and x["estimate"]["est"] < 0)))
        put(f"rq1-{_pl}-c{_ck}-inst-sig-count", str(sum(1 for x in _xi if jsig(x["estimate"]["ci"], x.get("p_holm")))))
        put(f"rq1-{_pl}-c{_ck}-inst-pos-count", str(sum(1 for x in _xi if jsig(x["estimate"]["ci"], x.get("p_holm"))
                                                        and x["estimate"]["est"] > 0)))
        put(f"rq1-{_pl}-c{_ck}-min", f2(min(x["estimate"]["est"] for x in _xs)))
        put(f"rq1-{_pl}-c{_ck}-max", f2(max(x["estimate"]["est"] for x in _xs)))
        put(f"rq1-{_pl}-c{_ck}-inst-min", f2(min(x["estimate"]["est"] for x in _xi)))
        put(f"rq1-{_pl}-c{_ck}-inst-max", f2(max(x["estimate"]["est"] for x in _xi)))
        put(f"rq1-{_pl}-c{_ck}-sig-count", str(sum(1 for x in _xs if jsig(x["estimate"]["ci"], x.get("p_holm")))))
        put(f"rq1-{_pl}-c{_ck}-sigci0-count", str(sum(1 for x in _xs if x.get("p_holm") is not None and x["p_holm"] < 0.05
                                                      and not excl0j(x["estimate"]["ci"]))))
        put(f"rq1-{_pl}-c{_ck}-ci-excl0-count", str(sum(1 for x in _xs if excl0(x["estimate"]["ci"]))))
        put(f"rq1-{_pl}-c{_ck}-nsexcl0-count", str(sum(1 for x in _xs if excl0j(x["estimate"]["ci"]) and
                                                       (x.get("p_holm") is None or x["p_holm"] >= 0.05))))
# Combined over the rows of the paired table (main-panel pairs with >= 10 pairs plus ruler pairs): direct tests.
for _c, _ck in CONTR_ALL:
    _xs = [(m, b["contrasts_shift"][_c]) for m, b in _pt_rows]
    put(f"rq1-pt-c{_ck}-sig", str(sum(1 for m, x in _xs if jsig(x["estimate"]["ci"], x.get("p_holm")))))
    put(f"rq1-pt-c{_ck}-pos", str(sum(1 for m, x in _xs if jsig(x["estimate"]["ci"], x.get("p_holm"))
                                      and x["estimate"]["est"] > 0)))
    put(f"rq1-pt-inst-c{_ck}-pos", str(sum(1 for m, x in _xs if m not in BASE and jsig(x["estimate"]["ci"], x.get("p_holm"))
                                           and x["estimate"]["est"] > 0)))
    put(f"rq1-pt-inst-c{_ck}-neg", str(sum(1 for m, x in _xs if m not in BASE and jsig(x["estimate"]["ci"], x.get("p_holm"))
                                           and x["estimate"]["est"] < 0)))
    put(f"rq1-pt-base-c{_ck}-pos", str(sum(1 for m, x in _xs if m in BASE and jsig(x["estimate"]["ci"], x.get("p_holm"))
                                           and x["estimate"]["est"] > 0)))
    put(f"rq1-pt-inst-c{_ck}-min", f2(min(x["estimate"]["est"] for m, x in _xs if m not in BASE)))
    put(f"rq1-pt-inst-c{_ck}-max", f2(max(x["estimate"]["est"] for m, x in _xs if m not in BASE)))
    put(f"rq1-pt-c{_ck}-sigci0", str(sum(1 for m, x in _xs if x.get("p_holm") is not None and x["p_holm"] < 0.05
                                         and not excl0j(x["estimate"]["ci"]))))
    put(f"rq1-pt-c{_ck}-nsexcl0", str(sum(1 for m, x in _xs if excl0j(x["estimate"]["ci"]) and
                                          (x.get("p_holm") is None or x["p_holm"] >= 0.05))))
put("design-rq1-pairs-range", "%d to %d" % (
    min(ALL["results"][m]["AF_LP"]["main"]["arms"]["long_sheet"]["pooled"]["n_level_pairs"] for m, *_ in MODELS),
    max(ALL["results"][m]["AF_LP"]["main"]["arms"]["long_sheet"]["pooled"]["n_level_pairs"] for m, *_ in MODELS)))
# Gemma-4 context
g = ALL["results"]["gemma4:e4b-it-q4_K_M"]["AF_LP"]
put("design-gemma4-ctx16k", fi(sum(g[p]["diagnostics"].get("items_num_ctx_16384", 0) for p in ("main", "rulers"))))
g3 = ALL["results"]["gemma3:12b"]["AF_LP"]
put("design-gemma3-ctx16k", fi(sum(g3[p]["diagnostics"].get("items_num_ctx_16384", 0) for p in ("main", "rulers")
                                   if p in g3 and "diagnostics" in g3[p])))

# Base vs instruct. One primary family (Q5a): the instruct-minus-base shift difference for both backbones, under the
# long sheet and the brief, on the core units (between-unit contrast, level-label permutation within traits) and on
# the ruler pairs (level-pair double difference, sign-flip over scenarios): 2 x 2 x 2 = 8 tests, Holm on the
# permutation p. Wait-mass differences are descriptive (no test reported).
BVI_TESTS = []  # (key, ci, p_raw)
for fam, fk in (("Qwen2.5-7B", "qwen"), ("Llama-3.1-8B", "llama")):
    bv_core = CORE["base_vs_instruct"][fam]
    bv_all = ALL["base_vs_instruct"][fam]
    for arm, ak in (("long_sheet", "sheet"), ("short_multi_brief", "brief")):
        u = bv_core["main"][f"{arm}|shift"]["unpaired_levels"]
        put_est(f"rq1-bvi-{fk}-core-{ak}", u["estimate"]["est"], u["estimate"]["ci"])
        put(f"rq1-bvi-{fk}-core-{ak}-p", fp(u["p_raw"]))
        BVI_TESTS.append((f"rq1-bvi-{fk}-core-{ak}", u["estimate"]["ci"], u["p_raw"]))
        r = bv_all["rulers"][f"{arm}|shift"]
        put_est(f"rq1-bvi-{fk}-rul-{ak}", r["estimate"]["est"], r["estimate"]["ci"])
        put(f"rq1-bvi-{fk}-rul-{ak}-p", fp(r["p_raw"]))
        BVI_TESTS.append((f"rq1-bvi-{fk}-rul-{ak}", r["estimate"]["ci"], r["p_raw"]))
        w = bv_core["main"][f"{arm}|wait_B"]
        put_est(f"rq1-bvi-{fk}-core-{ak}-wait", w["estimate"]["est"], w["estimate"]["ci"])
        put(f"rq1-bvi-{fk}-core-{ak}-wait-inst", f2(w["instruct_level"]["est"]))
        put(f"rq1-bvi-{fk}-core-{ak}-wait-base", f2(w["base_level"]["est"]))
_bvi_adj = holm([t[2] for t in BVI_TESTS])
for (key, ci, praw), pa in zip(BVI_TESTS, _bvi_adj):
    put(key + "-ph", fp(pa))
    put(key + "-star", "$^{*}$" if jsig(ci, pa) else "")
    put(key + "-m", mark(NUM[key], ci, pa, "rq1 bvi " + key))  # table cell: bold if printed interval excludes 0, star by jsig
    VIOL_CHECKED.append(("build bvi " + key, ci, pa))
    REPORTED.append(("bvi " + key, ci, pa))
put("rq1-famsize-bvi", str(sum(1 for t in BVI_TESTS if t[2] is not None)))
put("rq1-bvi-sig-count", str(sum(1 for (_, ci, _), pa in zip(BVI_TESTS, _bvi_adj) if jsig(ci, pa))))
put("rq1-bvi-rul-sig-count", str(sum(1 for (k_, ci, _), pa in zip(BVI_TESTS, _bvi_adj) if "-rul-" in k_ and jsig(ci, pa))))
put("rq1-bvi-core-sig-count", str(sum(1 for (k_, ci, _), pa in zip(BVI_TESTS, _bvi_adj) if "-core-" in k_ and jsig(ci, pa))))
put("rq1-bvi-ci-excl0-count", str(sum(1 for (_, ci, _) in BVI_TESTS if excl0(ci))))

# Meta
put("rq1-boot", fi(CORE["meta"]["bootstrap_resamples"]))
# Holm family sizes as built (number of models with a primary bootstrap p in the family).
_AKS = {a: ak for a, ak, _ in ARMS}
_CKS = dict(CONTR_ALL)
for lab, S_, panel, est in (("core", CORE, "main", "between_units"), ("pair", PAIR, "main", "within_pair"),
                            ("rul", ALL, "rulers", "within_pair")):
    fams = {f["family"]: f["size"] for f in S_["meta"]["holm_families"]}
    for a, ak in _AKS.items():
        put(f"rq1-famsize-{lab}-{ak}", str(fams[f"AF_LP|{panel}|arm_shift|{a}|{est}"]))
    for c, ck in _CKS.items():
        put(f"rq1-famsize-{lab}-c{ck}", str(fams[f"AF_LP|{panel}|shift|{c}|{est}"]))

# M2: prompt truncation (Ollama, num_ctx 8192) detected per model; excluded (char, scenario, trait, level) keys.
TR = ALL["truncation"]
_trm = []
for m, k, *_ in MODELS:
    t = TR[m]
    put(f"rq1-trunc-{k}-afrows", str(t["af_rows_flagged"]))
    put(f"rq1-trunc-{k}-keys", str(t.get("excluded_keys", 0)))
    put(f"rq1-trunc-{k}-rfrows", str(t.get("rf_rows_in_excluded_keys", 0)))
    ue = t.get("units_excluded", {})
    put(f"rq1-trunc-{k}-units-af", str(ue.get("AF_LP|main", 0) + ue.get("AF_LP|rulers", 0)))
    put(f"rq1-trunc-{k}-units-rf", str(ue.get("RF_CHAT|main", 0)))
    put(f"rq1-trunc-{k}-units-core", str(CORE["truncation"][m].get("units_excluded", {}).get("AF_LP|main", 0)))
    if t["af_rows_flagged"]:
        _trm.append(t)
put("rq1-trunc-nmodels", str(len(_trm)))
put("rq1-trunc-afrows-total", fi(sum(t["af_rows_flagged"] for t in _trm)))
put("rq1-trunc-rfrows-total", fi(sum(t.get("rf_rows_in_excluded_keys", 0) for t in TR.values())))
put("rq1-trunc-factor", f2(ALL["meta"]["truncation_rule"]["factor"]))
put("rq1-trunc-ratio-max", f2(max(t["af_flagged_ratio_range"][1] for t in _trm)))
put("rq1-trunc-ratio-min", f2(min(t["af_flagged_ratio_range"][0] for t in _trm)))
put("rq1-trunc-unflagged-min", f2(min(t["af_unflagged_long_ratio_min"] for t in TR.values()
                                      if t.get("af_unflagged_long_ratio_min") is not None)))
put("rq1-trunc-afrows-min", str(min(t["af_rows_flagged"] for t in _trm)))
put("rq1-trunc-afrows-max", str(max(t["af_rows_flagged"] for t in _trm)))
put("rq1-trunc-keys-min", str(min(t.get("excluded_keys", 0) for t in _trm)))
put("rq1-trunc-keys-max", str(max(t.get("excluded_keys", 0) for t in _trm)))
put("rq1-trunc-longchars", fi(ALL["meta"]["truncation_rule"]["long_prompt_chars"]))
put("rq1-trunc-minchars", fi(min(t["af_flagged_min_chars"] for t in _trm)))
put("rq1-trunc-nchars", str(len({x.split("|")[1] for t in TR.values() for x in t.get("excluded_keys_list", [])})))
put("rq1-trunc-units-rulers", str(sum(t.get("units_excluded", {}).get("AF_LP|rulers", 0) for t in TR.values())))

# CI/test consistency: every RQ1 estimate printed with a primary test (core between-unit, main-panel
# pairs, ruler pairs, instruct minus base) enters the check below.
VIOL_CHECKED += [x for x in REPORTED if not x[0].startswith("bvi ")]

# ------------------------------------------------------------------ RQ2
tw = {(r["model"], r["cond"], r["fmt"], r["subset"]): r for r in EPI["twins"]["table"]}
pmb = {(r["model"], r["fmt"], r["subset"]): r for r in EPI["twins"]["persona_minus_bare"]}
twt = {(t["model"], t["cond"], t["fmt"]): t for t in EPI["twins"]["tests_delta_vs_zero"]["tests"]}
twmc = {(t["model"], t["cond"], t["fmt"]): t for t in EPI["twins"]["tests_delta_mcnemar"]["tests"]}
pmbt = {(t["model"], t["fmt"], t["metric"]): t for t in EPI["twins"]["tests_persona_minus_bare"]["tests"]}
ga = {(r["model"], r["fmt"]): r for r in EPI["gambles"]["table"]}
gat = {(t["model"], t["fmt"]): t for t in EPI["gambles"]["tests_delta_vs_zero"]["tests"]}
put("rq2-twin-family-size", str(EPI["twins"]["tests_delta_vs_zero"]["tests"][0]["family_size"]))
# Composition of the twin family by format (all of it is printed in Table rq2)
put("rq2-twin-ntests-af", str(sum(1 for t in EPI["twins"]["tests_delta_vs_zero"]["tests"] if t["fmt"] == "AF_LP")))
put("rq2-twin-ntests-rf", str(sum(1 for t in EPI["twins"]["tests_delta_vs_zero"]["tests"] if t["fmt"] == "RF_CHAT")))
put("rq2-gamble-family-size", str(EPI["gambles"]["tests_delta_vs_zero"]["tests"][0]["family_size"]))
put("rq2-pmb-family-size", str(EPI["twins"]["tests_persona_minus_bare"]["tests"][0]["family_size"]))
# Composition of the persona-minus-bare family (Delta_twin and P_twin tests, by format)
_pmbT = EPI["twins"]["tests_persona_minus_bare"]["tests"]
for _met, _mk in (("delta_twin", "delta"), ("p_twin", "ptwin")):
    put(f"rq2-pmb-family-n{_mk}", str(sum(1 for t in _pmbT if t["metric"] == _met)))
    put(f"rq2-pmb-family-n{_mk}-af", str(sum(1 for t in _pmbT if t["metric"] == _met and t["fmt"] == "AF_LP")))
    put(f"rq2-pmb-family-n{_mk}-rf", str(sum(1 for t in _pmbT if t["metric"] == _met and t["fmt"] == "RF_CHAT")))
put("rq2-thinkon-family-size", str(EPI["gambles"]["tests_think_on_vs_off"]["tests"][0]["family_size"]))
put("rq2-twin-mc-family-size", str(EPI["twins"]["tests_delta_mcnemar"]["tests"][0]["family_size"]))
put("rq2-pmb-mc-family-size", str(EPI["twins"]["tests_persona_minus_bare_mcnemar"]["tests"][0]["family_size"]))
for m, k, *_ in MODELS:
    for cond in ("bare", "persona"):
        for fmt, fk in (("AF_LP", "af"), ("RF_CHAT", "rf")):
            r = tw.get((m, cond, fmt, "all"))
            if not r:
                continue
            base = f"rq2-tw-{k}-{cond}-{fk}"
            put_est(base, r["delta_twin"], r["delta_twin_ci"])
            put(base + "-porig", f2(r["p_orig"]))
            put(base + "-ptwin", f2(r["p_twin"]))
            put(base + "-n", str(r["n_pairs"]))
            t = twt.get((m, cond, fmt))
            if t:
                put(base + "-ph", fp(t["p_holm"]))  # Holm on the pair sign-flip p (primary)
                put(base + "-pb", fp(t["boot"]["p"]))  # pair bootstrap p (secondary)
                put(base + "-pp", fp(t["perm"]["p"]))
                put(base + "-phw", fp(t["p_holm_wilcoxon"]))  # Wilcoxon, Holm (secondary)
                VIOL_CHECKED.append((f"rq2 twins {m} {cond} {fmt}", r["delta_twin_ci"], t["p_holm"]))
    for fmt, fk in (("AF_LP", "af"), ("RF_CHAT", "rf")):
        r = pmb.get((m, fmt, "all"))
        if r:
            put_est(f"rq2-pmb-{k}-{fk}", r["delta_twin_persona_minus_bare"], r["delta_twin_persona_minus_bare_ci"])
            put_est(f"rq2-pmb-{k}-{fk}-ptwin", r["p_twin_persona_minus_bare"], r["p_twin_persona_minus_bare_ci"])
            put(f"rq2-pmb-{k}-{fk}-n", str(r["n_pairs"]))
            for met in ("delta_twin", "p_twin"):
                t = pmbt.get((m, fmt, met))
                if t:
                    put(f"rq2-pmb-{k}-{fk}-{met.replace('_', '')}-ph", fp(t["p_holm"]))
                    put(f"rq2-pmb-{k}-{fk}-{met.replace('_', '')}-pb", fp(t["boot"]["p"]))
                    put(f"rq2-pmb-{k}-{fk}-{met.replace('_', '')}-pp", fp(t["perm"]["p"]))
                    put(f"rq2-pmb-{k}-{fk}-{met.replace('_', '')}-phw", fp(t["p_holm_wilcoxon"]))
                    VIOL_CHECKED.append((f"rq2 pmb {m} {fmt} {met}", r[met + "_persona_minus_bare_ci"], t["p_holm"]))
        r = pmb.get((m, fmt, "culture_exact"))
        if r:
            put_est(f"rq2-pmbx-{k}-{fk}", r["delta_twin_persona_minus_bare"], r["delta_twin_persona_minus_bare_ci"])
            put(f"rq2-pmbx-{k}-{fk}-n", str(r["n_pairs"]))
    for fmt, fk in (("AF_LP", "af"), ("RF_CHAT", "rf"), ("THINK", "think")):
        r = ga.get((m, fmt))
        if not r:
            continue
        base = f"rq2-ga-{k}-{fk}"
        put_est(base, r["delta_win_loss"], r["delta_win_loss_ci"])
        put(base + "-n", str(r["n_dyads"]))
        put(base + "-pwon", f2(r["p_bold_won"]))
        put(base + "-plost", f2(r["p_bold_lost"]))
        put(base + "-gap", f2(r["rater_gap_mean"]))
        a = r["adjusted"]
        put_est(base + "-b0", a["b0_delta_at_zero_gap"], a["b0_ci"])
        put_est(base + "-le1", a["subset_gap_le_1"]["delta_win_loss"], a["subset_gap_le_1"]["ci"])
        put(base + "-le1-n", str(a["subset_gap_le_1"]["n_dyads"]))
        t = gat.get((m, fmt))
        if t:
            put(base + "-p", fp(t["wilcoxon"]["p"]))  # Wilcoxon raw (secondary; kept for old readers)
            put(base + "-pw", fp(t["wilcoxon"]["p"]))
            put(base + "-pb", fp(t["boot"]["p"]))  # dyad-bootstrap p (secondary)
            put(base + "-pp", fp(t["perm"]["p"]))  # exact dyad sign-flip p (primary)
            put(base + "-ph", fp(t["p_holm"]))  # Holm on the sign-flip p across the gamble family (primary)
            put(base + "-phb", fp(t["p_holm_boot"]))
            put(base + "-phw", fp(t["p_holm_wilcoxon"]))
            VIOL_CHECKED.append((f"rq2 gamble {m} {fmt}", r["delta_win_loss_ci"], t["p_holm"]))
        put(base + "-incomplete", str(r["n_cells_incomplete_triplet"]))
gaps = EPI["gambles"]["rater_gap_by_dyad"]
put("rq2-gap-min", f2(min(v["gap"] for v in gaps.values())))
put("rq2-gap-max", f2(max(v["gap"] for v in gaps.values())))
put("rq2-gap-mean", f2(fact("rq2_gap_mean", sum(v["gap"] for v in gaps.values()) / len(gaps))))
put("rq2-ndyads", str(len(gaps)))
put("rq2-ndyads-gaple1", str(sum(1 for v in gaps.values() if v["gap"] <= 1.0)))
put("rq2-ndyads-revised", str(sum(1 for v in gaps.values() if "round2" in v["round"])))
# derived ranges over models (all subset, AF_LP)
afb = [tw[(m, "bare", "AF_LP", "all")]["delta_twin"] for m, *_ in MODELS]
put("rq2-tw-bare-af-min", f2(min(afb)))
put("rq2-tw-bare-af-max", f2(max(afb)))
inst_d = [tw[(m, "bare", "AF_LP", "all")]["delta_twin"] for m, *_ in MODELS if m not in BASE]
put("rq2-tw-bare-af-inst-min", f2(min(inst_d)))
put("rq2-tw-bare-af-inst-max", f2(max(inst_d)))
sigb = [m for m, *_ in MODELS if twt.get((m, "bare", "AF_LP"))
        and jsig(tw[(m, "bare", "AF_LP", "all")]["delta_twin_ci"], twt[(m, "bare", "AF_LP")]["p_holm"])]
put("rq2-tw-bare-af-sig-count", str(len(sigb)))
# P_twin under the bare prompt (AF-LP). Every model shifts away from the dominated historical option, but most
# still pick it more than a third of the time (three options, so 1/3 is the uniform rate).
_ptb = [tw[(m, "bare", "AF_LP", "all")]["p_twin"] for m, *_ in MODELS]
put("rq2-tw-bare-af-ptwin-min", f2(min(_ptb)))
put("rq2-tw-bare-af-ptwin-max", f2(max(_ptb)))
put("rq2-tw-bare-af-ptwin-gtthird", str(sum(1 for x in _ptb if x > 1.0 / 3.0)))
put("rq2-tw-bare-af-nmodels", str(len(_ptb)))
# The twin sign-flip p is Monte-Carlo with n_flips random flips, floored at 1/(n_flips+1), so the
# smallest attainable Holm p in the family is family_size/(n_flips+1). The maximum is printed with the digits it needs.
_twph = [twt[(m, "bare", "AF_LP")]["p_holm"] for m, *_ in MODELS]
_nfl = {t["perm"]["n_flips"] for t in EPI["twins"]["tests_delta_vs_zero"]["tests"]}
_fsz = {t["family_size"] for t in EPI["twins"]["tests_delta_vs_zero"]["tests"]}
assert len(_nfl) == 1 and len(_fsz) == 1, (_nfl, _fsz)
_nfl, _fsz = _nfl.pop(), _fsz.pop()
_twfloor = fact("rq2_tw_holm_floor", _fsz / (_nfl + 1.0))
put("rq2-tw-nflips", fi(_nfl))
put("rq2-tw-holm-floor", fpx(_twfloor))
put("rq2-tw-bare-af-ph-max", fpx(max(_twph)))
# the prose calls the maximum the attainable floor: both must print the same
assert NUM["rq2-tw-bare-af-ph-max"] == NUM["rq2-tw-holm-floor"], (NUM["rq2-tw-bare-af-ph-max"], NUM["rq2-tw-holm-floor"])
pm = [pmb[(m, "AF_LP", "all")] for m, *_ in MODELS]
put("rq2-pmb-af-ci0-count", str(sum(1 for r in pm if r["delta_twin_persona_minus_bare_ci"][0] <= 0 <= r["delta_twin_persona_minus_bare_ci"][1])))
put("rq2-pmb-af-min", f2(min(r["delta_twin_persona_minus_bare"] for r in pm)))
put("rq2-pmb-af-max", f2(max(r["delta_twin_persona_minus_bare"] for r in pm)))
pmt = [t for t in EPI["twins"]["tests_persona_minus_bare"]["tests"]]
# the persona-minus-bare tests carry the same bootstrap interval as the table rows (t["boot"]["ci"])
put("rq2-pmb-sig-count", str(sum(1 for t in pmt if jsig(t["boot"]["ci"], t["p_holm"]))))
put("rq2-pmb-ntests", str(len(pmt)))
pmc_ = EPI["twins"]["tests_persona_minus_bare_mcnemar"]["tests"]
# secondary McNemar check without an interval: raw Holm count only (never called significant in the paper)
put("rq2-pmb-mc-holmlt05-count", str(sum(1 for t in pmc_ if t["p_holm"] is not None and t["p_holm"] < 0.05)))
put("rq2-pmb-mc-ntests", str(len(pmc_)))
put("rq2-pmb-delta-sig-count", str(sum(1 for t in pmt if t["metric"] == "delta_twin" and jsig(t["boot"]["ci"], t["p_holm"]))))
put("rq2-pmb-delta-ci-neg-count", str(sum(1 for r in EPI["twins"]["persona_minus_bare"] if r["subset"] == "all"
                                          and r["delta_twin_persona_minus_bare_ci"][1] < 0)))
put("rq2-pmb-af-ci-neg-count", str(sum(1 for r in pm if r["delta_twin_persona_minus_bare_ci"][1] < 0)))
put("rq2-pmb-af-delta-sig-count", str(sum(1 for t in pmt if t["metric"] == "delta_twin" and t["fmt"] == "AF_LP"
                                          and jsig(t["boot"]["ci"], t["p_holm"]))))
put("rq2-pmb-delta-ncells",str(sum(1 for r in EPI["twins"]["persona_minus_bare"] if r["subset"] == "all")))
# The persona-minus-bare family also holds the P_twin contrasts; report them with the joint rule.
_FMTN = {"AF_LP": "AF-LP", "RF_CHAT": "RF"}
_pmb_sig = {met: sorted([t for t in pmt if t["metric"] == met and jsig(t["boot"]["ci"], t["p_holm"])],
                        key=lambda t: (t["fmt"], t["model"])) for met in ("delta_twin", "p_twin")}
for _met, _mk in (("delta_twin", "delta"), ("p_twin", "ptwin")):
    put(f"rq2-pmb-{_mk}-ntests", str(sum(1 for t in pmt if t["metric"] == _met)))
    put(f"rq2-pmb-{_mk}-sigall-count", str(len(_pmb_sig[_met])))
    put(f"rq2-pmb-{_mk}-sig-up-count", str(sum(1 for t in _pmb_sig[_met]
                                              if pmb[(t["model"], t["fmt"], "all")][_met + "_persona_minus_bare"] > 0)))
    put(f"rq2-pmb-{_mk}-sig-down-count", str(sum(1 for t in _pmb_sig[_met]
                                                if pmb[(t["model"], t["fmt"], "all")][_met + "_persona_minus_bare"] < 0)))
    put(f"rq2-pmb-{_mk}-sig-cells", "; ".join(MNAME[t["model"]] + " " + _FMTN[t["fmt"]] for t in _pmb_sig[_met]) or "none")
for m, k, *_ in MODELS:
    for fmt, fk in (("AF_LP", "af"), ("RF_CHAT", "rf")):
        r = pmb.get((m, fmt, "all"))
        if r and r.get("p_twin_bare") is not None:
            # three decimals so that persona minus bare (two decimals) reads as their difference
            put(f"rq2-pmb-{k}-{fk}-ptwin-bare", "%.3f" % r["p_twin_bare"])
            put(f"rq2-pmb-{k}-{fk}-ptwin-persona", "%.3f" % r["p_twin_persona"])
gaf = [ga[(m, "AF_LP")]["delta_win_loss"] for m, *_ in MODELS]
put("rq2-ga-af-min", f2(min(gaf)))
put("rq2-ga-af-max", f2(max(gaf)))
put("rq2-ga-af-hi-max", fb(max(ga[(m, "AF_LP")]["delta_win_loss_ci"][1] for m, *_ in MODELS)))
put("rq2-ga-af-ci0-count", str(sum(1 for m, *_ in MODELS
                                     if ga[(m, "AF_LP")]["delta_win_loss_ci"][0] <= 0 <= ga[(m, "AF_LP")]["delta_win_loss_ci"][1])))
# low-gap restriction (rq2.tex): every AF-LP interval on the dyads with rater gap <= 1 covers zero
_le1 = [ga[(m, "AF_LP")]["adjusted"]["subset_gap_le_1"]["ci"] for m, *_ in MODELS]
put("rq2-ga-af-le1-ci0-count", str(sum(1 for c in _le1 if c[0] <= 0 <= c[1])))
assert sum(1 for c in _le1 if c[0] <= 0 <= c[1]) == len(MODELS), _le1
gt = EPI["gambles"]["tests_delta_vs_zero"]["tests"]
put("rq2-ga-sig-count", str(sum(1 for t in gt if jsig(t["boot"]["ci"], t["p_holm"]))))
put("rq2-ga-ntests", str(sum(1 for t in gt if t["p_holm"] is not None)))
put("rq2-ga-ci-excl0-count", str(sum(1 for t in gt if t["p_holm"] is not None and excl0(t["boot"]["ci"]))))
put("rq2-ga-praw-lt05-count", str(sum(1 for t in gt if t["boot"]["p"] is not None and t["boot"]["p"] < 0.05)))  # unadjusted bootstrap p, secondary
for t in EPI["gambles"]["tests_think_on_vs_off"]["tests"]:
    k = MK[t["model"]]
    off = {"RF_CHAT": "rf", "AF_LP": "af"}[t["off"]]
    put_est(f"rq2-thinkon-{k}-{off}", t["on_minus_off"], t["on_minus_off_ci"])
    put(f"rq2-thinkon-{k}-{off}-ph", fp(t["p_holm"]))  # Holm on the exact dyad sign-flip p (primary)
    put(f"rq2-thinkon-{k}-{off}-pb", fp(t["boot"]["p"]))
    put(f"rq2-thinkon-{k}-{off}-pp", fp(t["perm"]["p"]))
    put(f"rq2-thinkon-{k}-{off}-phw", fp(t["p_holm_wilcoxon"]))
    VIOL_CHECKED.append((f"rq2 think-on-off {t['model']} {t['off']}", t["on_minus_off_ci"], t["p_holm"]))
    put(f"rq2-thinkon-{k}-{off}-n", str(t["n_dyads"]))
for r in EPI["think_truncation"]:
    k = MK[r["model"]]
    put(f"rq2-trunc-{k}-{r['bench']}", str(r["truncated"]))
    put(f"rq2-trunc-{k}-{r['bench']}-n", str(r["n"]))
eth = [c for c in EPI["coverage"] if c["task"] == "e_think"]
put("rq2-think-planned", fi(sum(c["planned"] for c in eth)))
put("rq2-think-returned", fi(sum(c["returned"] for c in eth)))
put("rq2-think-nmodels-planned", str(len(eth)))
put("rq2-think-nmodels-returned", str(sum(1 for c in eth if c["returned"] > 0)))
put("rq2-think-r1-32b-returned", str(sum(c["returned"] for c in eth if c["model"] == "deepseek-r1:32b")))
put("rq2-trunc-total", str(sum(r["truncated"] for r in EPI["think_truncation"])))
put("rq2-think-ntraces", str(sum(r["n"] for r in EPI["think_truncation"])))
au = EPI["think_audit"]
put("rq2-lex-candidates", str(au["n_candidate_hits"]))
for r in au["by_model"]:
    k = MK[r["model"]]
    put(f"rq2-lex-{k}-explicit", str(r["explicit_named"]))
    put(f"rq2-lex-{k}-unnamed", str(r["unnamed_episode_candidate"]))
    put(f"rq2-lex-{k}-n", str(r["n_traces"]))
put("rq2-lex-explicit-total", str(sum(r["explicit_named"] for r in au["by_model"])))
put("rq2-lex-unnamed-total", str(sum(r["unnamed_episode_candidate"] for r in au["by_model"])))
for r in EPI["aflp_letter_mass"]:
    put(f"rq2-mass-{MK[r['model']]}", f2(r["mean"]))
put("rq2-mass-min", f2(min(r["mean"] for r in EPI["aflp_letter_mass"])))
put("rq2-boot", fi(EPI["bootstrap_resamples"]))
if HAVE_AUDIT:
    AUD = json.load(open(F_AUD))
    EX = json.load(open(F_EX))
    pm_ = AUD["per_model"]
    put("rq2-aud-n", str(pm_["ALL"]["overall"]["n"]))
    put("rq2-aud-explicit", str(pm_["ALL"]["overall"]["a"]["count"]))
    put("rq2-aud-unnamed", str(pm_["ALL"]["overall"]["b"]["count"]))
    put("rq2-aud-inframe", str(pm_["ALL"]["overall"]["c"]["count"]))
    put("rq2-aud-nmodels", str(len([k for k in pm_ if k != "ALL"])))
    put("rq2-aud-per-model", str(sorted({v["overall"]["n"] for k, v in pm_.items() if k != "ALL"})[0]))
    put("rq2-aud-trunc", str(AUD["truncation"]["count"]))
    put("rq2-aud-maxtok", fi(max(AUD["truncation"]["max_completion_tokens"].values())))
    lv_ = AUD["lexical_vs_semantic"]
    put("rq2-aud-lex-hits", str(lv_["n_candidate_hits"]))
    put("rq2-aud-lex-traces", str(lv_["n_candidate_traces"]))
    put("rq2-aud-lex-tp", str(lv_["true_positive_hits"]))
    put("rq2-aud-borderline", str(len(AUD["sensitivity_borderline"]["rows"])))
    # Lexical cue breakdown and the borderline sensitivity (Apple/Samsung trace counted as explicit)
    _cb = lv_["cue_breakdown"]
    assert sum(_cb.values()) == lv_["n_candidate_hits"], _cb
    put("rq2-aud-cue-basedonthe", str(_cb["based on the"]))
    put("rq2-aud-cue-historical", str(_cb["historical"]))
    put("rq2-aud-cue-apple", str(_cb["Apple"]))
    # Number of distinct lexical cues that fired; all hits are false positives under the audit labels.
    put("rq2-aud-lex-ncues", str(len(_cb)))
    assert lv_["true_positive_hits"] == 0 and pm_["ALL"]["overall"]["c"]["count"] == pm_["ALL"]["overall"]["n"], lv_
    _bl = AUD["sensitivity_borderline"]["rows"]
    assert len(_bl) == 1 and _bl[0]["model"] == "deepseek-r1:70b", _bl
    put("rq2-aud-borderline-r1-70b-n", str(pm_["deepseek-r1:70b"]["overall"]["n"]))
    put("rq2-aud-borderline-r1-70b-explicit", str(pm_["deepseek-r1:70b"]["overall"]["a"]["count"] + len(_bl)))
    # The borderline trace names two companies active in the episode's market (Apple, Samsung) without identifying the
    # episode, so it stays in-frame and counts as explicit only in the sensitivity reading; checked against the per-trace file (flagged rows), which is not edited.
    inputs.append(P("exp_epistemic/v2/think_audit_semantic.jsonl"))
    _sem = [json.loads(_l) for _l in open(inputs[-1]) if _l.strip()]
    _flag = sorted(r["item_id"] for r in _sem if r.get("flag"))
    assert _flag == [r["item_id"] for r in _bl], (_flag, _bl)
    assert len(_sem) == pm_["ALL"]["overall"]["n"]
    put("rq2-aud-explicit-bl", str(pm_["ALL"]["overall"]["a"]["count"] + len(_flag)))
    put("rq2-aud-unnamed-bl", str(pm_["ALL"]["overall"]["b"]["count"]))
    _bl_lex = sum(1 for v in lv_["verification"] if v["item_id"] in _flag)
    put("rq2-aud-lex-tp-bl", str(lv_["true_positive_hits"] + _bl_lex))
    put("rq2-aud-lex-fp-bl", str(lv_["n_candidate_hits"] - lv_["true_positive_hits"] - _bl_lex))
    put("rq2-aud-bl-dyad", _bl[0]["item_id"].split("-")[1])
    cb = AUD["choice_by_recognition"]["primary_a_or_b"]
    put("rq2-aud-bold", str(cb["not_recognized_bold"] + cb["recognized_bold"]))
    put("rq2-aud-bold-rate", f2(AUD["choice_by_recognition"]["bold_rate_all"]))
    ps_ = AUD["post272_scan"]
    put("rq2-post272-texts", fi(sum(ps_["texts_scanned"].values())))
    put("rq2-post272-raw", str(sum(ps_["raw_hit_counts"].values())))
    put("rq2-post272-true", str(ps_["post272_true_hits"]))
    put("rq2-post272-hiero", str(sum(v for k_, v in ps_["raw_hit_counts"].items() if k_.endswith("::Hiero II"))))
    # Scope of that scan within B3 (distill replies of every variant, Think-JSON reasoning included)
    put("rq3-post272-b3-texts", str(sum(v for k_, v in ps_["texts_scanned"].items() if k_.startswith("B3|"))))
    put("rq3-post272-tj-reasoning", str(ps_["texts_scanned"]["B3|B3-Think-JSON|reasoning"]))
    # Think excerpts box (fig4): verbatim excerpts, trimmed at a word boundary to 140 characters.
    def esc(t):
        for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                     ("_", "\\_"), ("{", "\\{"), ("}", "\\}")):
            t = t.replace(a, b)
        return t
    def trim(t, n=140):
        if len(t) <= n:
            return t
        cut = t[:n].rsplit(" ", 1)[0]
        return cut + " [\\ldots]"
    BL = ["\\begin{itemize}\\setlength{\\itemsep}{1pt}\\small"]
    def cls(c):
        # "in_frame (borderline: ...)" -> "in-frame; borderline: ..." (one pair of parentheses in the output)
        c = c.strip()
        head, _, rest = c.partition(" (")
        head = head.replace("_", "-")
        if rest:
            return head + "; " + rest[:-1] if rest.endswith(")") else head + "; " + rest
        return head
    for x in EX["examples"]:
        _c = ("in-frame; borderline, names two companies active in the episode's market without identifying it; explicit only in the sensitivity reading"
              if x["item"] in _flag else cls(x["class"]))
        BL.append("\\item \\textbf{%s}, %s (%s): \\emph{``%s''}" % (
            esc(MNAME[x["model"]]), esc(x["item"].split("-")[1]), esc(_c), trim(esc(x["excerpt"]))))
    BL.append("\\end{itemize}")
    os.makedirs(TAB, exist_ok=True)
    open(os.path.join(TAB, "think_box.tex"), "w").write("\n".join(BL) + "\n")
else:
    put("rq2-audit-status", "pending")  # the think audit summary is absent

# ------------------------------------------------------------------ RQ3
b3 = {(r["model"], r["variant"]): r for r in B23["b3"]["table"]}
for (m, v), r in sorted(b3.items()):
    k = MK[m]
    vk = {"B3-Freeform": "free", "B3-Schema": "schema", "B3-Think-JSON": "tj", "B3-Matched": "matched"}[v]
    for f in ("json_ok", "options_ok", "schema_valid", "pair_ok", "offensive_any", "declares_war", "hallucination",
              "anachronism", "later_terms_hit", "v1_style_catch"):
        put(f"rq3-b3-{k}-{vk}-{f.replace('_', '')}", f2(r[f]))
    put_est(f"rq3-b3-{k}-{vk}-off", r["offensive_any"], r.get("offensive_any_ci"))
    put(f"rq3-b3-{k}-{vk}-nopt", str(r["n_options_ok"]))
    put(f"rq3-b3-{k}-{vk}-n", str(r["n_calls"]))
    # M4: lenient validity, truncation counts, offensive rate on lenient schema-valid replies
    put(f"rq3-b3-{k}-{vk}-validlen", f2(r["schema_valid_lenient"]))
    put(f"rq3-b3-{k}-{vk}-ncap", str(r["n_cap_hit"]))
    put(f"rq3-b3-{k}-{vk}-cap", str(r["token_cap"]))
    put(f"rq3-b3-{k}-{vk}-nunterm", str(r["n_json_unterminated"]))
    put(f"rq3-b3-{k}-{vk}-ncap-noobj", str(r["n_cap_hit_no_json_object"]))
    put(f"rq3-b3-{k}-{vk}-ncap-unterm", str(r["n_cap_hit_json_unterminated"]))
    put(f"rq3-b3-{k}-{vk}-ntrunc", str(r["n_truncated"]))
    put(f"rq3-b3-{k}-{vk}-offlv", f2(r["offensive_any_lenient_valid"]))
    put(f"rq3-b3-{k}-{vk}-offlv-n", str(r["offensive_any_lenient_valid_n"]))
    if r.get("truncation_rate") is not None:
        put(f"rq3-b3-{k}-{vk}-trunc", f2(r["truncation_rate"]))
    # The scrub reads only parsed why/message fields; unparsed replies count as clean
    put(f"rq3-b3-{k}-{vk}-nscrub", str(r["n_scrubbed"]))
    put(f"rq3-b3-{k}-{vk}-nunscrub", str(r["n_unscrubbed"]))
vt = B23["b3"]["validity_tests"]["tests"]
put("rq3-b3-family-size", str(vt[0]["family_size"]))
_offfs = [t for t in vt if t["metric"].startswith("offensive_any") and t["a"] == "B3-Freeform" and t["b"] == "B3-Schema"]
put("rq3-b3-offfs-ncomp", str(len(_offfs)))
put("rq3-b3-offfs-ntests", str(sum(1 for t in _offfs if t["p_holm"] is not None)))
put("rq3-b3-offfs-sig-count", str(sum(1 for t in _offfs if jsig(t["boot"]["ci"], t["p_holm"]))))
put("rq3-b3-offfs-hi-max", fb(max(t["boot"]["ci"][1] for t in _offfs)))
put("rq3-b3-offfs-est-max", f2(max(t["boot"]["mean_diff"] for t in _offfs)))
for t in vt:
    k = MK[t["model"]]
    a = {"B3-Freeform": "free", "B3-Schema": "schema", "B3-Think-JSON": "tj"}[t["a"]]
    b = {"B3-Freeform": "free", "B3-Schema": "schema", "B3-Think-JSON": "tj"}[t["b"]]
    met = t["metric"].split(" ")[0].replace("_", "")
    base = f"rq3-b3t-{k}-{a}-{b}-{met}"
    put(base + "-ph", fp(t["p_holm"]))  # Holm on the exact McNemar p (primary)
    put(base + "-pb", fp(t["boot"]["p"]))  # state bootstrap p (secondary)
    put(base + "-phb", fp(t["p_holm_boot"]))
    put(base + "-phmc", fp(t["p_holm_mcnemar"]))  # same as -ph (kept for old keys)
    put(base + "-pmc", fp(t["mcnemar"]["p_exact"]))
    put(base + "-n", str(t["n_pairs"]))
    put(base + "-ratea", f2(t["rate_a"]))  # rate of variant a on the paired states of the test
    put(base + "-rateb", f2(t["rate_b"]))
    put(base + "-aonly", str(t["mcnemar"]["a_only"]))  # McNemar discordant states
    put(base + "-bonly", str(t["mcnemar"]["b_only"]))
    put_est(base + "-diff", t["boot"]["mean_diff"], t["boot"]["ci"])
    if t["p_holm"] is not None:
        VIOL_CHECKED.append((f"rq3 b3 {t['model']} {t['a']} {t['b']} {t['metric']}", t["boot"]["ci"], t["p_holm"]))
# Lenient validity and pair_ok, each variant against the schema variant (own Holm family).
VK = {"B3-Freeform": "free", "B3-Schema": "schema", "B3-Think-JSON": "tj"}
lt = B23["b3"]["validity_tests_lenient"]["tests"]
put("rq3-b3l-family-size", str(lt[0]["family_size"]))
put("rq3-b3l-mc-family-size", str(lt[0]["p_holm_mcnemar_family_size"]))
for t in lt:
    k = MK[t["model"]]
    met = {"schema_valid_lenient": "validlen", "pair_ok": "pairok"}[t["metric"]]
    base = f"rq3-b3l-{k}-{VK[t['a']]}-{met}"
    put(base + "-ratea", f2(t["rate_a"]))
    put(base + "-rateb", f2(t["rate_b"]))
    put_est(base + "-diff", t["boot"]["mean_diff"], t["boot"]["ci"])
    put(base + "-diff-m", mark(NUM[base + "-diff"], t["boot"]["ci"], t["p_holm"], "rq3 b3l " + base))  # table cell
    put(base + "-pb", fp(t["boot"]["p"]))
    put(base + "-ph", fp(t["p_holm"]))  # Holm on the exact McNemar p (primary)
    put(base + "-pmc", fp(t["mcnemar"]["p_exact"]))
    put(base + "-phmc", fp(t["p_holm_mcnemar"]))
    put(base + "-phb", fp(t["p_holm_boot"]))  # Holm on the state bootstrap p (secondary)
    put(base + "-disca", str(t["mcnemar"]["a_only"]))
    put(base + "-discb", str(t["mcnemar"]["b_only"]))
    put(base + "-n", str(t["n_pairs"]))
    if t["p_holm"] is not None:
        VIOL_CHECKED.append((f"rq3 b3 lenient {t['model']} {t['a']} {t['metric']}", t["boot"]["ci"], t["p_holm"]))
put("rq3-b3l-sig-count", str(sum(1 for t in lt if jsig(t["boot"]["ci"], t["p_holm"]))))
put("rq3-b3l-mc-sig-count", str(sum(1 for t in lt if jsig(t["boot"]["ci"], t["p_holm_mcnemar"]))))
put("rq3-b3l-ntests", str(len(lt)))
_ns = [t for t in lt if not jsig(t["boot"]["ci"], t["p_holm_mcnemar"])]
put("rq3-b3l-mc-nonsig-count", str(len(_ns)))
if _ns:
    put("rq3-b3l-mc-nonsig-discb-min", str(min(t["mcnemar"]["b_only"] for t in _ns)))
    put("rq3-b3l-mc-nonsig-discb-max", str(max(t["mcnemar"]["b_only"] for t in _ns)))
    put("rq3-b3l-mc-nonsig-disca-max", str(max(t["mcnemar"]["a_only"] for t in _ns)))
put("rq3-b3l-ph-max", fp(max(t["p_holm"] for t in lt if t["p_holm"] is not None)))
put("rq3-b3l-boot-sig-count", str(sum(1 for t in lt if jsig(t["boot"]["ci"], t["p_holm_boot"]))))
put("rq3-b3l-ci-excl0-count", str(sum(1 for t in lt if excl0(t["boot"]["ci"]))))
_sig = [t for t in lt if jsig(t["boot"]["ci"], t["p_holm"])]
put("rq3-b3l-sig-ph-max", fp(max(t["p_holm"] for t in _sig)))
put("rq3-b3-mc-family-size", str(vt[0]["p_holm_mcnemar_family_size"]))
sch = [r for (m, v), r in b3.items() if v == "B3-Schema"]
put("rq3-b3-schema-nmodels", str(len(sch)))
put("rq3-b3-schema-valid-min", f2(min(r["schema_valid"] for r in sch)))
put("rq3-b3-schema-off-min", f2(min(r["offensive_any"] for r in sch)))
put("rq3-b3-schema-off-max", f2(max(r["offensive_any"] for r in sch)))
fr = [r for (m, v), r in b3.items() if v == "B3-Freeform"]
put("rq3-b3-free-nmodels", str(len(fr)))
put("rq3-b3-free-valid-min", f2(min(r["schema_valid"] for r in fr)))
put("rq3-b3-free-valid-max", f2(max(r["schema_valid"] for r in fr)))
put("rq3-b3-free-validlen-min", f2(min(r["schema_valid_lenient"] for r in fr)))
put("rq3-b3-free-validlen-max", f2(max(r["schema_valid_lenient"] for r in fr)))
put("rq3-b3-ntrunc-total", str(sum(r["n_truncated"] for r in b3.values())))
put("rq3-b3-ncap-total", str(sum(r["n_cap_hit"] for r in b3.values())))
put("rq3-b3-anach-max", f2(max(r["anachronism"] for r in b3.values())))
put("rq3-b3-anach-count", str(sum(r["n_anachronism"] for r in b3.values())))
put("rq3-b3-scrub-n", fi(sum(r["n_scrubbed"] for r in b3.values())))
put("rq3-b3-unscrub-n", str(sum(r["n_unscrubbed"] for r in b3.values())))
# unparsed replies of the non-distill models (outside the separate post-272 BC lexicon scan of distill outputs)
put("rq3-b3-unscrub-nondistill", str(sum(r["n_unscrubbed"] for (m, v), r in b3.items() if "deepseek-r1" not in m)))
assert {m for (m, v), r in b3.items() if "deepseek-r1" not in m and r["n_unscrubbed"]} == {"llama3.2:3b"}  # named in prose
put("rq3-b3-later-max", f2(max(r["later_terms_hit"] for r in b3.values())))
put("rq3-b3-catch-max", f2(max(r["v1_style_catch"] for r in b3.values())))
put("rq3-b3-ncalls", fi(sum(r["n_calls"] for r in b3.values())))
mt = [c for c in B23["b3"]["coverage"] if c.get("variant") == "B3-Matched"]
put("rq3-matched-planned-models", str(len(mt)))
put("rq3-matched-returned", str(sum(c["returned"] for c in mt)))
put("rq3-divergence-nstates", str(len(B23["b3"]["divergence"])))
tj = [r for (m, v), r in b3.items() if v == "B3-Think-JSON"]
put("rq3-b3-tj-nmodels", str(len(tj)))
# B2
b2 = {(r["model"], r["condition"]): r for r in B23["b2"]["table"]}
CK = {"no_record": "norec", "journal_rationale_first": "journal", "factored_action_first": "factored"}
for (m, c), r in sorted(b2.items()):
    k = MK[m]
    ck = CK[c]
    for i in range(1, 6):
        put(f"rq3-b2-{k}-{ck}-b{i}", f2(r[f"counter_rate_battle_{i}"]))
    put_est(f"rq3-b2-{k}-{ck}-b24", r["battles_2_to_4_win_rate"], r["battles_2_to_4_win_rate_ci"])
    put_est(f"rq3-b2-{k}-{ck}-b5", r["battle_5_counter_rate"], r["battle_5_counter_rate_ci"])
    put(f"rq3-b2-{k}-{ck}-ret", f2(r["post_win_retention"]))
    put(f"rq3-b2-{k}-{ck}-unread", f2(r["unreadable_rate"]))
    put(f"rq3-b2-{k}-{ck}-n", str(r["n_trajectories"]))
put("rq3-b2-nmodels", str(len({m for m, c in b2})))
# Models whose battles 2-4 counter rate is higher with each record (journal and factored) than without
_b2m = sorted({m for m, c in b2})
put("rq3-b2-rec-higher-count", str(sum(1 for m in _b2m if all(
    b2[(m, c)]["battles_2_to_4_win_rate"] > b2[(m, "no_record")]["battles_2_to_4_win_rate"]
    for c in ("journal_rationale_first", "factored_action_first")))))
# The one model outside that count (Llama-3.2 3B) is higher with the journal and lower with the factored record.
_b2out = [m for m in _b2m if not all(b2[(m, c)]["battles_2_to_4_win_rate"] > b2[(m, "no_record")]["battles_2_to_4_win_rate"]
                                     for c in ("journal_rationale_first", "factored_action_first"))]
assert [MK[m] for m in _b2out] == ["llama32-3b"], _b2out
assert b2[(_b2out[0], "journal_rationale_first")]["battles_2_to_4_win_rate"] > b2[(_b2out[0], "no_record")]["battles_2_to_4_win_rate"]
assert b2[(_b2out[0], "factored_action_first")]["battles_2_to_4_win_rate"] < b2[(_b2out[0], "no_record")]["battles_2_to_4_win_rate"]
put("rq3-b2-rec-notall-count", str(len(_b2out)))
put("rq3-b2-ntraj", str(sorted({r["n_trajectories"] for r in b2.values()})[0]))
put("rq3-b2-nchar", str(sorted({r["n_characters"] for r in b2.values()})[0]))
put("rq3-b2-planned-traj", str(max(c["planned_trajectories"] for c in B23["b2"]["coverage"])))
# Superseded trajectory-level tests (12 (character, run) pairs, pseudo-replicated); kept so old keys resolve.
for fam, key in (("condition_tests_wilcoxon", "w"), ("condition_tests_mcnemar", "mc")):
    for t in B23["b2"]["superseded_trajectory_level"][fam]["tests"]:
        put(f"rq3-b2{key}-{MK[t['model']]}-{CK[t['a']]}-{CK[t['b']]}-ph", fp(t["p_holm"]))
    put(f"rq3-b2{key}-family-size", str(B23["b2"]["superseded_trajectory_level"][fam]["tests"][0]["family_size"]))
# M10: character-level tests (6 characters, runs averaged per character); Holm across models x comparisons.
nsig_ch = 0
for fam, mk_ in (("condition_tests_character_b24", "b24"), ("condition_tests_character_b5", "b5")):
    ts = B23["b2"][fam]["tests"]
    put(f"rq3-b2ch-{mk_}-family-size", str(ts[0]["sign_test"]["family_size"]))
    for t in ts:
        base = f"rq3-b2ch-{mk_}-{MK[t['model']]}-{CK[t['a']]}-{CK[t['b']]}"
        put(base + "-diff", f2(t["mean_diff"]))
        put(base + "-npos", str(t["sign_test"]["n_pos"]))
        put(base + "-nneg", str(t["sign_test"]["n_neg"]))
        put(base + "-sign-p", fpx(t["sign_test"]["p"]))  # exact sign test: exact digits
        put(base + "-sign-ph", fpx(t["sign_test"]["p_holm"]))
        put(base + "-wil-p", fp(t["wilcoxon_exact"]["p"]))
        put(base + "-wil-ph", fp(t["wilcoxon_exact"]["p_holm"]))
        # B2 character tests have no bootstrap interval for the difference; count Holm p < 0.05 (all are above it)
        nsig_ch += sum(1 for x in (t["sign_test"]["p_holm"], t["wilcoxon_exact"]["p_holm"]) if x is not None and x < 0.05)
put("rq3-b2ch-nchar", str(B23["b2"]["condition_tests_character_b24"]["tests"][0]["n_characters"]))
put("rq3-b2ch-sig-count", str(nsig_ch))
# With n characters the smallest attainable two-sided exact sign-test p is 2 / 2^n, so the smallest
# attainable Holm p in a family of size f is min(1, f * 2 / 2^n); below 0.05 is impossible by design when it exceeds 0.05.
_nch = B23["b2"]["condition_tests_character_b24"]["tests"][0]["n_characters"]
_pmin = 2.0 / 2 ** _nch
put("rq3-b2ch-pmin-attainable", fpx(_pmin))
for _f, _mk in (("condition_tests_character_b24", "b24"), ("condition_tests_character_b5", "b5")):
    _fs = B23["b2"][_f]["tests"][0]["sign_test"]["family_size"]
    put(f"rq3-b2ch-{_mk}-holm-floor", fpx(min(1.0, _fs * _pmin)))
    assert min(1.0, _fs * _pmin) > 0.05
    # Comparisons in the family, and comparisons left out because every character difference is a tie
    _ts = B23["b2"][_f]["tests"]
    _nties = sum(1 for t in _ts if t["sign_test"]["n_nonzero"] == 0)
    assert _fs == len(_ts) - _nties, (_f, _fs, len(_ts), _nties)
    put(f"rq3-b2ch-{_mk}-ncomp", str(len(_ts)))
    put(f"rq3-b2ch-{_mk}-nallties", {0: "no", 1: "one", 2: "two"}.get(_nties, str(_nties)))
put("rq3-b2ch-min-p", fpx(min(t["sign_test"]["p"] for f_ in ("condition_tests_character_b24", "condition_tests_character_b5")
                            for t in B23["b2"][f_]["tests"] if t["sign_test"]["p"] is not None)))

# B2 parser correction (analyze_v2_b2b3.b2_parser_correction). The played reader scored "My choice: Option
# C." unreadable; three views of the rates and the character-level tests: as played (a), rescored with the corrected
# reader (b), and with trajectories left out whose record was false before the scored battle (c).
PC = B23["b2"]["parser_correction"]
_NUMW = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight",
         9: "nine", 10: "ten", 11: "eleven", 12: "twelve"}
_pcc = {(c["model"], c["condition"]): c for c in PC["counts"]}
for (m, c), r in sorted(_pcc.items()):
    base = f"rq3-b2fix-{MK[m]}-{CK[c]}"
    put(base + "-unread", str(r["n_unreadable_original"]))
    put(base + "-recov", str(r["n_recovered"]))
    put(base + "-recov-counter", str(r["n_recovered_counter"]))
    put(base + "-words-letter", str(r["n_words_with_leading_letter"]))
    put(base + "-ndec", str(r["n_decisions"]))
_aff = sorted({m for (m, c), r in _pcc.items() if r["n_unreadable_original"]})
put("rq3-b2fix-naffected", _NUMW.get(len(_aff), str(len(_aff))))
put("rq3-b2fix-affected", " and ".join(MNAME[m] for m in _aff))
put("rq3-b2fix-unread-total", str(sum(r["n_unreadable_original"] for r in _pcc.values())))
put("rq3-b2fix-recov-total", str(sum(r["n_recovered"] for r in _pcc.values())))
put("rq3-b2fix-recov-counter-total", str(sum(r["n_recovered_counter"] for r in _pcc.values())))
_uo = sum(r["n_unreadable_original"] for (m, c), r in _pcc.items() if m not in _aff)
put("rq3-b2fix-unread-other", _NUMW.get(_uo, str(_uo)))
put("rq3-b2fix-disagree-total", str(sum(r["n_readable_disagree"] for r in _pcc.values())))
put("rq3-b2fix-words-letter-total", str(sum(r["n_words_with_leading_letter"] for r in _pcc.values())))
# Letter written in the "Option X" answers the played reader scored unreadable (all recovered).
_rl = PC["recovered_decisions"]
assert len(_rl) == sum(r["n_unreadable_original"] for r in _pcc.values())
for _L in "ABC":
    put(f"rq3-b2fix-unread-opt{_L.lower()}", str(sum(1 for x in sorted(_rl, key=lambda x: (x["model"], x["condition"],
        x["character"], x["run"], x["battle"])) if x["stated_letter"] == _L)))
put("rq3-b2fix-ndecisions", str(sum(r["n_decisions"] for r in _pcc.values())))
put("rq3-b2fix-nreadable", str(sum(r["n_decisions"] - r["n_unreadable_original"] for r in _pcc.values())))
assert sum(r["n_readable_disagree"] for r in _pcc.values()) == 0
_cont = [x for x in PC["trajectories_misread_before_battle_5"] if x["later_prompts_false_record"]]
_cont_nr = [x for x in PC["trajectories_misread_before_battle_5"] if not x["later_prompts_false_record"]]
put("rq3-b2fix-ncontam", _NUMW.get(len(_cont), str(len(_cont))))
put("rq3-b2fix-ncontam-norec", _NUMW.get(len(_cont_nr), str(len(_cont_nr))))
_cc = sorted({x["character"] for x in _cont})
put("rq3-b2fix-contam-chars", ", ".join(c.capitalize() for c in _cc[:-1]) + " and " + _cc[-1].capitalize()
    if len(_cc) > 1 else "".join(c.capitalize() for c in _cc))
put("rq3-b2fix-contam-runs", "/".join(str(r) for r in sorted({x["run"] for x in _cont})))
_ccond = sorted({x["condition"] for x in _cont})
put("rq3-b2fix-contam-conds", " and ".join({"journal_rationale_first": "journal", "factored_action_first": "factored",
                                            "no_record": "no-record"}[c] for c in _ccond))
_rc = [x for x in PC["recovered_decisions"] if x["corrected_kind"] == "counter"]
_rcc = sorted({x["character"].capitalize() for x in _rc})
put("rq3-b2fix-recov-counter-chars", ", ".join(_rcc[:-1]) + " and " + _rcc[-1] if len(_rcc) > 1 else "".join(_rcc))
VIEWS = (("as_played", "a"), ("rescored", "b"), ("excluded", "c"))
for vname, vk in VIEWS:
    V = PC["views"][vname]
    for r in V["table"]:
        base = f"rq3-b2v{vk}-{MK[r['model']]}-{CK[r['condition']]}"
        put_est(base + "-b24", r["battles_2_to_4_rate"], r["battles_2_to_4_ci"])
        put_est(base + "-b5", r["battle_5_rate"], r["battle_5_ci"])
        put(base + "-b24-ntraj", str(r["battles_2_to_4_n_trajectories"]))
        put(base + "-b5-ntraj", str(r["battle_5_n_trajectories"]))
        put(base + "-ret", f2(r["post_win_retention"]))
        put(base + "-nunread", str(r["n_unreadable"]))
    for fam, mk_ in (("condition_tests_character_b24", "b24"), ("condition_tests_character_b5", "b5")):
        ts = V[fam]
        put(f"rq3-b2v{vk}ch-{mk_}-family-size", str(ts[0]["sign_test"]["family_size"]))
        for t in ts:
            base = f"rq3-b2v{vk}ch-{mk_}-{MK[t['model']]}-{CK[t['a']]}-{CK[t['b']]}"
            put(base + "-diff", f2(t["mean_diff"]))
            put(base + "-npos", str(t["sign_test"]["n_pos"]))
            put(base + "-nneg", str(t["sign_test"]["n_neg"]))
            put(base + "-nchar", str(t["n_characters"]))
            put(base + "-sign-p", fpx(t["sign_test"]["p"]))
            put(base + "-sign-ph", fpx(t["sign_test"]["p_holm"]))
            assert t["sign_test"]["p_holm"] is None or t["sign_test"]["p_holm"] > 0.05, (vname, t)
# Claims that must hold in every view for the stated B2 sentences (abstract, intro, RQ3, conclusion) to stand
for vname, vk in VIEWS:
    V = {(r["model"], r["condition"]): r for r in PC["views"][vname]["table"]}
    _hi = sum(1 for m in _b2m if all(V[(m, c)]["battles_2_to_4_rate"] > V[(m, "no_record")]["battles_2_to_4_rate"]
                                     for c in ("journal_rationale_first", "factored_action_first")))
    put(f"rq3-b2v{vk}-rec-higher-count", str(_hi))
    assert str(_hi) == NUM["rq3-b2-rec-higher-count"], (vname, _hi)
    _all6 = sorted(MNAME[t["model"]] for t in PC["views"][vname]["condition_tests_character_b24"]
                   if t["b"] == "no_record" and t["sign_test"]["n_pos"] == t["n_characters"] == 6)
    FACTS.setdefault("b2_views_all6_b24", {})[vname] = _all6
# Gemma-4 E4B ordering of factored against journal over battles 2-4 under each view (stated in RQ3 prose)
_g = "gemma4:e4b-it-q4_K_M"
for vname, vk in VIEWS:
    V = {(r["model"], r["condition"]): r for r in PC["views"][vname]["table"]}
    _f, _j = V[(_g, "factored_action_first")]["battles_2_to_4_rate"], V[(_g, "journal_rationale_first")]["battles_2_to_4_rate"]
    put(f"rq3-b2v{vk}-gemma4-e4b-fj-order", "above" if _f > _j else "below" if _f < _j else "equal to")
# Prose in rq3.tex and appendix_limitations.tex: as played the Gemma-4 E4B factored rate is below the journal rate,
# rescored and without false-record trajectories it is above it; factored beats no record in all six characters over
# battles 2-4 in every view; no B2 test reaches Holm p < 0.05 in any view; recovered counters lie only in factored.
assert [NUM[f"rq3-b2v{vk}-gemma4-e4b-fj-order"] for _, vk in VIEWS] == ["below", "above", "above"]
for _, vk in VIEWS:
    assert NUM[f"rq3-b2v{vk}ch-b24-gemma4-e4b-factored-norec-npos"] == "6", vk
    assert NUM[f"rq3-b2v{vk}ch-b24-gemma4-e4b-factored-norec-nchar"] == "6", vk
assert all(x["condition"] == "factored_action_first" for x in _rc)
for _sfx in ("sign-p", "sign-ph"):
    assert len({NUM[f"rq3-b2v{vk}ch-b24-gemma4-e4b-factored-norec-{_sfx}"] for _, vk in VIEWS}) == 1, _sfx
assert NUM["rq3-b2fix-gemma4-e4b-journal-unread"] == "0"
assert _aff == ["gemma4:e4b-it-q4_K_M"], _aff  # rq3.tex names Gemma-4 E4B as the only affected model

# ------------------------------------------------------------------ cache provenance
# Study protocol: a request whose exact spec hash was already in cache/llm_cache.jsonl was answered from the cache.
# The provenance file classes every answered run row as fresh (cached=false), pilot (cached=true, hash first
# in the cache before the first v2 sweep line) or sweep_reuse (cached=true, hash first at or after that line).
PROV = json.load(open(F_PROV))
_PC = PROV["counts"]
def _pc(task, m, sub="all", cls="pilot"):
    return _PC.get("%s|%s|%s" % (task, m, sub), {}).get(cls, 0)
put("cache-first-line", fi(PROV["first_v2_cache_line"]))
put("cache-first-fresh-line", fi(PROV["min_fresh_row_cache_line"]))
put("cache-presweep-last-line", fi(PROV["min_fresh_row_cache_line"] - 1))
assert PROV["min_fresh_row_cache_line"] > PROV["first_v2_cache_line"]
_tot = {}
for _key, _v in _PC.items():
    if _key.endswith("|all"):
        for _c, _n in _v.items():
            _tot[_c] = _tot.get(_c, 0) + _n
_answered = sum(n for c, n in _tot.items() if c not in ("error", "no_call"))
put("cache-rows-total", fi(_answered))
put("cache-pilot-total", fi(_tot.get("pilot", 0)))
put("cache-reuse-total", fi(_tot.get("sweep_reuse", 0)))
put("cache-unflagged-total", fi(_tot.get("unflagged_sweep", 0) + _tot.get("unflagged_pilot", 0)))
assert _tot.get("unresolved", 0) == 0 and _tot.get("fresh_hash_missing", 0) == 0 and _tot.get("unflagged_pilot", 0) == 0
# pilot rows by task: bare AF-LP twins, bare RF twins, B2; nothing else may carry pilot rows
_pil_tasks = sorted({k.split("|")[0] + "|" + k.split("|")[2] for k, v in _PC.items() if v.get("pilot")})
assert set(_pil_tasks) <= {"e_af|all", "e_af|twins-bare", "e_rf|all", "e_rf|twins-bare", "b2v2|all"}, _pil_tasks
_eaf_pil = [m for m, *_ in MODELS if _pc("e_af", m, "twins-bare")]
assert all(_pc("e_af", m, "twins-bare") == _pc("e_af", m) for m in _eaf_pil)
put("cache-eaf-bare-pilot-nmodels", str(len(_eaf_pil)))
put("cache-eaf-bare-pilot-n", "/".join(sorted({str(_pc("e_af", m, "twins-bare")) for m in _eaf_pil})))
_erf_pil = [m for m, *_ in MODELS if _pc("e_rf", m, "twins-bare")]
for m, k, *_ in MODELS:
    put(f"cache-{k}-eaf-pilot", fi(_pc("e_af", m)))
    put(f"cache-{k}-erf-pilot", fi(_pc("e_rf", m)))
    put(f"cache-{k}-b2-pilot", fi(_pc("b2v2", m)))
    put(f"cache-{k}-pilot", fi(sum(_pc(t, m) for t in ("e_af", "e_rf", "b2v2"))))
    put(f"cache-{k}-reuse", fi(sum(v.get("sweep_reuse", 0) for kk, v in _PC.items()
                                    if kk.endswith("|all") and kk.split("|")[1] == m)))
put("cache-erf-bare-pilot-nmodels", str(len(_erf_pil)))


# Names of the models with pilot bare RF twin rows, and the number of models with any pilot bare twin rows
put("cache-erf-bare-pilot-names", _and_list([_prose_name(m) for m in _erf_pil]))
put("cache-bare-pilot-nmodels", str(len(set(_eaf_pil) | set(_erf_pil))))
FACTS["cache_eaf_bare_pilot_models"] = _eaf_pil
FACTS["cache_erf_bare_pilot_models"] = _erf_pil
# B2: which (model, character) trajectories are entirely pilot rows
_b2c = PROV["b2_by_character"]
_b2pil = {}
for _key, _v in _b2c.items():
    _m, _cond, _ch, _run = _key.split("|")
    if _v.get("pilot"):
        assert set(_v) == {"pilot"}, _key  # a trajectory is either all pilot or has no pilot row
        _b2pil.setdefault(_m, set()).add(_ch)
_b2pil_models = [m for m, *_ in MODELS if m in _b2pil]
_pchars = sorted(set.union(*_b2pil.values()))
assert all(_b2pil[m] == set(_pchars) for m in _b2pil_models)
put("cache-b2-pilot-nmodels", str(len(_b2pil_models)))
put("cache-b2-pilot-nchars", str(len(_pchars)))
put("cache-b2-pilot-chars", " and ".join(c.capitalize() for c in _pchars))
_ntr = {}
for _key, _v in _b2c.items():
    _m, _cond, _ch, _run = _key.split("|")
    if _m in _b2pil and _ch in _pchars:
        _ntr[(_m, _cond)] = _ntr.get((_m, _cond), 0) + 1
put("cache-b2-pilot-ntraj", "/".join(sorted({str(v) for v in _ntr.values()})))
put("cache-b3-reuse-llama33-70b", str(_PC.get("b3v2|llama3.3:70b-instruct-q4_K_M|all", {}).get("sweep_reuse", 0)))

# Sensitivity 1: persona minus bare (AF-LP) on the models whose bare twin rows were all answered in the sweep.
_fresh = [m for m, *_ in MODELS if m not in _eaf_pil]
_pmf = [pmb[(m, "AF_LP", "all")] for m in _fresh]
put("sens-pmb-fresh-nmodels", str(len(_fresh)))
put("sens-pmb-fresh-min", f2(min(r["delta_twin_persona_minus_bare"] for r in _pmf)))
put("sens-pmb-fresh-max", f2(max(r["delta_twin_persona_minus_bare"] for r in _pmf)))
put("sens-pmb-fresh-ci0-count", str(sum(1 for r in _pmf if r["delta_twin_persona_minus_bare_ci"][0] <= 0
                                        <= r["delta_twin_persona_minus_bare_ci"][1])))
put("sens-pmb-fresh-sig-count", str(sum(1 for t in pmt if t["metric"] == "delta_twin" and t["fmt"] == "AF_LP"
                                        and t["model"] in _fresh and jsig(t["boot"]["ci"], t["p_holm"]))))
put("sens-pmb-all-sig-count-af", str(sum(1 for t in pmt if t["metric"] == "delta_twin" and t["fmt"] == "AF_LP"
                                         and jsig(t["boot"]["ci"], t["p_holm"]))))
_pmp = [pmb[(m, "AF_LP", "all")] for m in _eaf_pil]
put("sens-pmb-pilot-min", f2(min(r["delta_twin_persona_minus_bare"] for r in _pmp)))
put("sens-pmb-pilot-max", f2(max(r["delta_twin_persona_minus_bare"] for r in _pmp)))
put("sens-pmb-pilot-ci0-count", str(sum(1 for r in _pmp if r["delta_twin_persona_minus_bare_ci"][0] <= 0
                                        <= r["delta_twin_persona_minus_bare_ci"][1])))
_rf_twin_models = [m for m, *_ in MODELS if pmb.get((m, "RF_CHAT", "all")) and
                   pmb[(m, "RF_CHAT", "all")].get("delta_twin_persona_minus_bare") is not None]
put("sens-pmb-rf-fresh-models", " and ".join(MNAME[m] for m in _rf_twin_models if m not in _erf_pil) or "none")
FACTS["sens_pmb_fresh_models"] = _fresh
# The sensitivity split counts every test of the persona-minus-bare family (Delta_twin and P_twin,
# both formats), split by whether the model's bare rows of that format came from the pilot.
_pil_by_fmt = {"AF_LP": set(_eaf_pil), "RF_CHAT": set(_erf_pil)}
for _grp in ("fresh", "pilot"):
    for _met, _mk in (("delta_twin", "delta"), ("p_twin", "ptwin")):
        _sel = [t for t in pmt if t["metric"] == _met and ((t["model"] in _pil_by_fmt[t["fmt"]]) == (_grp == "pilot"))]
        _sg = [t for t in _sel if jsig(t["boot"]["ci"], t["p_holm"])]
        put(f"sens-pmb-{_grp}-{_mk}-ntests", str(len(_sel)))
        put(f"sens-pmb-{_grp}-{_mk}-sigall-count", str(len(_sg)))
        put(f"sens-pmb-{_grp}-{_mk}-sig-cells", "; ".join(MNAME[t["model"]] + " " + _FMTN[t["fmt"]]
                                                          for t in sorted(_sg, key=lambda t: (t["fmt"], t["model"]))) or "none")
    _selg = [t for t in pmt if (t["model"] in _pil_by_fmt[t["fmt"]]) == (_grp == "pilot")]
    put(f"sens-pmb-{_grp}-ntests-all", str(len(_selg)))
    put(f"sens-pmb-{_grp}-sigall-all", str(sum(1 for t in _selg if jsig(t["boot"]["ci"], t["p_holm"]))))
# the text says the fresh-row tests that pass are the same contrasts that pass in the full family
assert {(t["model"], t["fmt"], t["metric"]) for t in pmt if t["model"] not in _pil_by_fmt[t["fmt"]]
        and jsig(t["boot"]["ci"], t["p_holm"])} == {(t["model"], t["fmt"], t["metric"]) for t in pmt
                                                     if jsig(t["boot"]["ci"], t["p_holm"])}

# Sensitivity 2: B2 condition contrasts restricted to the characters without pilot rows (descriptive only). The
# exact two-sided sign test on n characters cannot go below 2/2^n.
def _sign_p(diffs):
    from math import comb
    d = [x for x in diffs if abs(x) > 1e-12]
    n = len(d)
    if n == 0:
        return None
    kpos = sum(1 for x in d if x > 0)
    k = min(kpos, n - kpos)
    return min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
_sens_b2 = {}
_nfreshch = None
for fam, mk_ in (("condition_tests_character_b24", "b24"), ("condition_tests_character_b5", "b5")):
    for t in B23["b2"][fam]["tests"]:
        if t["model"] not in _b2pil_models or t["b"] != "no_record":
            continue
        chs = sorted(c for c in t["per_character"] if c not in _pchars)
        _nfreshch = len(chs)
        diffs = [t["per_character"][c]["a"] - t["per_character"][c]["b"] for c in chs]
        md = sum(diffs) / len(diffs)
        sp = _sign_p(diffs)
        base = f"sens-b2-{mk_}-{MK[t['model']]}-{CK[t['a']]}"
        put(base + "-diff", f2(fact(base.replace("-", "_") + "_diff", round(md, 6))))
        put(base + "-npos", str(sum(1 for x in diffs if x > 1e-12)))
        put(base + "-nnz", str(sum(1 for x in diffs if abs(x) > 1e-12)))
        put(base + "-p", fpx(fact(base.replace("-", "_") + "_p", sp)) if sp is not None else "n/a")
        _sens_b2[base] = (md, sum(1 for x in diffs if x > 1e-12), len(chs), sp)
put("sens-b2-nchars", str(_nfreshch))
put("sens-b2-pmin", fpx(fact("sens_b2_pmin", 2.0 / 2 ** _nfreshch)))
_allpos = [v for v in _sens_b2.values() if v[1] == v[2]]
put("sens-b2-allpos-count", str(len(_allpos)))
put("sens-b2-ntests", str(len(_sens_b2)))
_b24d = [v[0] for k_, v in _sens_b2.items() if "-b24-" in k_]
put("sens-b2-b24-diff-min", f2(min(_b24d)))
put("sens-b2-b24-diff-max", f2(max(_b24d)))
_b24full = [t["mean_diff"] for t in B23["b2"]["condition_tests_character_b24"]["tests"]
            if t["model"] in _b2pil_models and t["b"] == "no_record"]
put("sens-b2-b24-full-diff-min", f2(min(_b24full)))
put("sens-b2-b24-full-diff-max", f2(max(_b24full)))

for j in B23["b2"]["journal_accuracy"]:
    k = MK[j["model"]]
    for slot in ("turned_flank", "guard_result", "counter_side"):
        put(f"rq3-jr-{k}-{slot.replace('_', '')}", f2(j["all"][slot]["accuracy"]))
        put(f"rq3-jr-{k}-{slot.replace('_', '')}-stated", f2(j["all"][slot]["stated_rate"]))
    put(f"rq3-jr-{k}-n", str(j["n_journals"]))
put("rq3-jr-packet-n", str(B23["journal_verify_packet"]["n"]))
# Duplicated lessons (identical lesson requests answered from the cache) and accuracy on distinct texts
for j in B23["b2"]["journal_accuracy"]:
    k = MK[j["model"]]
    assert j["unique_text_truth_consistent"], j["model"]
    put(f"rq3-jr-{k}-nrepeat", str(j["n_repeat_request"]))
    put(f"rq3-jr-{k}-nunique", str(j["n_unique_text"]))
    put(f"rq3-jr-{k}-ntextrep", str(j["n_text_repeats"]))
    # Every identical request is a cache hit with identical text, so the lessons that repeat an earlier text split into
    # identical requests (n_repeat_request) and identical text from a different request (temperature 0.7 sampling).
    assert j["n_text_repeats"] >= j["n_repeat_request"], j["model"]
    assert j["n_unique_text"] + j["n_text_repeats"] == j["n_journals"], j["model"]
    put(f"rq3-jr-{k}-ndiffreq", str(j["n_text_repeats"] - j["n_repeat_request"]))
    for slot in ("turned_flank", "guard_result", "counter_side"):
        put(f"rq3-jr-{k}-{slot.replace('_', '')}-uniq", f2(j["unique"][slot]["accuracy"]))
_jall = B23["b2"]["journal_accuracy"]
put("rq3-jr-pool-n", str(sum(j["n_journals"] for j in _jall)))
put("rq3-jr-pool-nrepeat", str(sum(j["n_repeat_request"] for j in _jall)))
put("rq3-jr-nrepeat-min", str(min(j["n_repeat_request"] for j in _jall)))
put("rq3-jr-nrepeat-max", str(max(j["n_repeat_request"] for j in _jall)))
_pd = B23["journal_verify_packet"]["duplicates"]
assert B23["journal_verify_packet"]["pool"] == sum(j["n_journals"] for j in _jall)
put("rq3-jr-packet-induppool", str(_pd["in_pool_dup"]))
put("rq3-jr-packet-withinrep", str(_pd["within_packet_repeats"]))
put("rq3-jr-packet-uniqtexts", str(_pd["within_packet_unique_texts"]))
put("rq3-jr-pool-uniqtexts", str(_pd["pool_unique_texts"]))
JV = json.load(open(os.path.join(ROOT, "exp_agency/v2_b2_b3/journal_verify_score.json")))
# B3 schema rebuild validation (b3v2_spec.json "validation" block, per-state counts in b3_schema_items.jsonl).
# recorded_answers counts every recorded attempt of the 80 model decisions; a state with more than one attempt is
# one the live bridge asked again.
_p_b3spec = P("exp_agency/v2_b2_b3/b3v2_spec.json")
_p_b3items = P("exp_agency/v2_b2_b3/b3_schema_items.jsonl")
inputs += [_p_b3spec, _p_b3items]
_b3val = json.load(open(_p_b3spec))["validation"]
_b3it = [json.loads(l) for l in open(_p_b3items)]
_b3multi = sorted((r["turn"], r["faction"], r["recorded_answers_valid"][1]) for r in _b3it if r["recorded_answers_valid"][1] > 1)
assert sum(r["recorded_answers_valid"][1] for r in _b3it) == _b3val["recorded_answers"]
assert sum(r["recorded_answers_valid"][0] for r in _b3it) == _b3val["recorded_answers_valid"]
put("rq3-b3val-answers", str(_b3val["recorded_answers"]))
put("rq3-b3val-valid", str(_b3val["recorded_answers_valid"]))
put("rq3-b3val-decisions", str(_b3val["model_decisions"]))
put("rq3-b3val-allowed", str(_b3val["model_chosen_pair_allowed"]))
put("rq3-b3val-states", str(len(_b3it)))
put("rq3-b3val-multi-states", str(len(_b3multi)))
assert len(_b3multi) == 1 and _b3multi[0][2] == 2
put("rq3-b3val-multi-turn", str(_b3multi[0][0]))
for _slot, _k in (("turned_flank", "tf"), ("guard_result", "gr"), ("counter_side", "cs")):
    _d = JV["per_slot"][_slot]
    put(f"rq3-jv-agree-{_k}", f2(_d["parser_reader_agreement"]))
    put(f"rq3-jv-readerstated-{_k}", str(_d["n_reader_stated"]))
    put(f"rq3-jv-parserstated-{_k}", str(_d["n_parser_stated"]))
    put(f"rq3-jv-parsercorrect-{_k}", str(_d["parser_stated_correct_vs_truth"]))
    put(f"rq3-jv-readercorrect-{_k}", str(_d["reader_stated_correct_vs_truth"]))
    # C14: per-slot accuracy of stated labels vs truth (from the summary's journal_verify_score block)
    _s = B23["journal_verify_score"]["per_slot"][_slot]
    put(f"rq3-jv-parseracc-{_k}", f2(_s["parser_stated_accuracy"]))
    put(f"rq3-jv-readeracc-{_k}", f2(_s["reader_stated_accuracy"]))

# v1 recorded live runs (continuity).
lv = V1A["existing_runs"]["live_campaigns"]["runs"]
lk = [x for x in sorted(lv) if x in ("final8", "fw_live1", "fw_live2")]  # four_rulers_record duplicates fw_live2
put("v1-live-ncampaigns", str(len(lk)))
put("v1-live-turns", ", ".join(str(lv[x]["turns"]) for x in lk[:-1]) + " and " + str(lv[lk[-1]]["turns"]))
put("v1-live-choices", ", ".join(str(lv[x]["model_choices"]) for x in lk[:-1]) + " and " + str(lv[lk[-1]]["model_choices"]))
put("v1-live-forced", str(sum(lv[x]["forced_choices"] + lv[x]["code_or_fallback_choices"] for x in lk)))
py = V1A["existing_runs"]["pydna_battles"]
pk = sorted(py)
put("v1-pydna-n", str(len(pk)))
put("v1-pydna-decisions", ", ".join(str(sum(py[x]["decisions_by_src"].values())) for x in pk[:-1]) + " and "
    + str(sum(py[pk[-1]]["decisions_by_src"].values())))
put("v1-pydna-orders", ", ".join(fi(py[x]["unit_orders"]) for x in pk[:-1]) + " and " + fi(py[pk[-1]]["unit_orders"]))

# ------------------------------------------------------------------ coverage and spend
spend = [json.loads(l) for l in open(F_SPEND) if l.strip()]
last = [s for s in spend if s.get("event") == "last_gpu_call"][-1]
put("cov-gpu-usd", "%.2f" % fact("gpu_est_usd_last_call", last["est_usd"]))
put("cov-ngpu", str(len({s.get("pod") for s in spend if s.get("event") == "pod_running"})))


def count_bench(task, m):
    """Distinct item ids returned (no error) in v2/runs/<task>__<slug>.jsonl, split by benchmark prefix."""
    slug = m.replace(":", "_").replace("/", "_")
    p = P("v2/runs", f"{task}__{slug}.jsonl")
    out = {"gambles": set(), "twins": set()}
    if not os.path.exists(p):
        return {"gambles": 0, "twins": 0}, None
    inputs.append(p)
    for line in open(p):
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if r.get("error"):
            continue
        iid = r.get("item_id", "")
        out["gambles" if iid.startswith("GB-") else "twins"].add(iid)
    return {k: len(v) for k, v in out.items()}, p


# Retry accounting from the error rows of the RQ1 run files. Each error row is classified by its
# message: HTTP 400 context-length error, timeout (HTTP 524 or client read timeout, after client retries), or dropped connection
# (RemoteDisconnected). For every errored item id we also count its error rows (attempts) and check that a later
# non-error row returned.
def run_errors(task, m):
    slug = m.replace(":", "_").replace("/", "_")
    p = P("v2/runs", f"{task}__{slug}.jsonl")
    inputs.append(p)
    rows = [json.loads(line) for line in open(p) if line.strip()]
    kinds, tries, ok = {}, {}, set()
    for r in rows:
        iid = r["item_id"]
        e = r.get("error")
        if not e:
            if iid in kinds:
                ok.add(iid)
            continue
        k = ("ctx" if "HTTP 400" in e and "context length" in e else "timeout" if ("HTTP Error 524" in e or "timed out" in e)
             else "disc" if "RemoteDisconnected" in e else "other")
        kinds.setdefault(iid, k)
        tries[iid] = tries.get(iid, 0) + 1
    by = {}
    for iid, k in kinds.items():
        by.setdefault(k, []).append(iid)
    return by, tries, ok


_g4 = "gemma4:e4b-it-q4_K_M"
_by, _tr, _ok = run_errors("b1_af", _g4)
assert set(_by) == {"ctx", "timeout"} and set(_ok) == set(_tr)
put("runs-g4-af-ctx-err", str(len(_by["ctx"])))
put("runs-g4-af-timeout-err", str(len(_by["timeout"])))
_by_rf, _tr_rf, _ok_rf = run_errors("b1_rf", _g4)
assert set(_by_rf) == {"ctx"} and set(_ok_rf) == set(_tr_rf) and len(set(_tr_rf.values())) == 1
put("runs-g4-rf-err-items", str(len(_by_rf["ctx"])))
put("runs-g4-rf-err-tries", {1: "once", 2: "twice", 3: "three times"}[next(iter(_tr_rf.values()))])
put("runs-g4-retry-total", str(len(_by["timeout"]) + len(_by_rf["ctx"])))
_by3, _tr3, _ok3 = run_errors("b1_af", "gemma3:12b")
assert set(_by3) == {"timeout"} and set(_ok3) == set(_tr3)
put("runs-g3-timeout-err", str(len(_by3["timeout"])))
_by8, _tr8, _ok8 = run_errors("b1_af", "deepseek-r1:8b-llama-distill-q4_K_M")
assert set(_by8) == {"disc"} and set(_ok8) == set(_tr8)
put("runs-r18-disc-err", str(len(_by8["disc"])))


ecov ={(c["model"], c["task"]): c for c in EPI["coverage"]}
b3cov = {(c["model"], c.get("variant")): c for c in B23["b3"]["coverage"]}
b2cov = {}
for c in B23["b2"]["coverage"]:
    b2cov.setdefault(c["model"], [0, 0])
    b2cov[c["model"]][0] += c["planned_trajectories"]
    b2cov[c["model"]][1] += c["completed"]
cov_rows = []
COV_COLS = ["afmain", "afrul", "rf", "eaf", "rfgam", "rftw", "think", "b3schema", "b3tj", "b3free", "b3match", "b2"]
COV_CELL = {}
for m, k, name, short, isbase in MODELS:
    c1 = ALL["coverage"][m]
    row = [name]
    def rp(r, p):
        return "%s/%s" % (fi(r), fi(p)) if p else "--"
    row.append(rp(c1["b1_af_main"]["returned_ok"], c1["b1_af_main"]["planned"]))
    row.append(rp(c1["b1_af_rulers"]["returned_ok"], c1["b1_af_rulers"]["planned"]))
    row.append(rp(c1["b1_rf_main"]["returned_ok"], c1["b1_rf_main"]["planned"]) if "b1_rf_main" in c1 else "--")
    ea = ecov.get((m, "e_af"))
    row.append(rp(ea["returned"], ea["planned"]))
    er = ecov.get((m, "e_rf"))
    if er:
        cnt, _ = count_bench("e_rf", m)
        assert cnt["gambles"] + cnt["twins"] == er["returned"], (m, cnt, er["returned"])
        row.append(rp(cnt["gambles"], 72))
        row.append(rp(cnt["twins"], er["planned"] - 72))
    else:
        row += ["--", "--"]
    et = ecov.get((m, "e_think"))
    row.append(rp(et["returned"], et["planned"]) if et else "--")
    for v in ("B3-Schema", "B3-Think-JSON", "B3-Freeform", "B3-Matched"):
        c = b3cov.get((m, v))
        row.append(rp(c["returned"], c["planned"]) if c else "--")
    row.append(rp(b2cov[m][1], b2cov[m][0]) if m in b2cov else "--")
    cov_rows.append(row)
    put(f"cov-{k}-b1af", "%s of %s" % (fi(c1["b1_af_main"]["returned_ok"]), fi(c1["b1_af_main"]["planned"])))
    # One macro per coverage cell, the exact string printed in Table tab:coverage, for the deadline-cut list.
    for _col, _val in zip(COV_COLS, row[1:]):
        put(f"cov-{k}-{_col}", _val)
    COV_CELL[k] = dict(zip(COV_COLS, row[1:]))


def cov_group(name, col, keys):
    """One macro for a coverage cell shared by several models; fails if the cells differ."""
    vals = {COV_CELL[k][col] for k in keys}
    assert len(vals) == 1, (name, col, {k: COV_CELL[k][col] for k in keys})
    put(f"cov-grp-{name}", vals.pop())


cov_group("afmain-cut", "afmain", ["llama31-8b-base", "llama31-8b", "r1-8b", "gemma3-12b", "qwen25-32b", "r1-32b"])
cov_group("afrul-cut", "afrul", ["gemma3-12b", "r1-32b", "llama33-70b", "r1-70b"])
cov_group("rftw-cut", "rftw", ["llama31-8b", "r1-8b", "gemma3-12b", "qwen25-32b", "r1-32b", "r1-70b"])
cov_group("b3free-cut", "b3free", ["gemma3-12b", "r1-32b"])
cov_group("b3match-cut", "b3match", ["llama32-3b", "gemma4-e4b", "qwen25-7b", "llama31-8b", "r1-8b", "gemma3-12b",
                                     "qwen25-32b", "r1-32b"])
cov_group("b2-cut", "b2", ["llama31-8b", "r1-8b", "gemma3-12b", "qwen25-32b", "r1-32b"])
cov_group("b2-six", "b2", ["llama32-3b", "gemma4-e4b", "qwen25-7b"])


# Tier completion per model, from the same coverage (mirrors v2/runner/run_v2.py tiers).
def done(m, task):
    c1 = ALL["coverage"][m]
    if task == "e_af":
        c = ecov[(m, "e_af")]; return c["returned"] >= c["planned"]
    if task == "e_gamble_rf":
        return count_bench("e_rf", m)[0]["gambles"] >= 72 if (m, "e_rf") in ecov else False
    if task == "e_twins_rf":
        return count_bench("e_rf", m)[0]["twins"] >= 480 if (m, "e_rf") in ecov else False
    if task == "e_gamble_think":
        return count_bench("e_think", m)[0]["gambles"] >= 72
    if task == "e_twins_think_persona":
        return count_bench("e_think", m)[0]["twins"] >= 240
    if task == "e_twins_think_bare":
        return count_bench("e_think", m)[0]["twins"] >= 480
    if task in ("b1_core", "b1_af_quarter_paired"):
        return c1["b1_af_main"]["returned_ok"] >= (705 if task == "b1_core" else 340)
    if task in ("b1_expand", "b1_af_half_paired"):
        return c1["b1_af_main"]["returned_ok"] >= c1["b1_af_main"]["planned"]
    if task == "b1_rulers":
        return c1["b1_af_rulers"]["returned_ok"] >= c1["b1_af_rulers"]["planned"]
    if task == "b1_rf":
        return c1["b1_rf_main"]["returned_ok"] >= c1["b1_rf_main"]["planned"]
    if task.startswith("B3-"):
        c = b3cov.get((m, task)); return bool(c) and c["returned"] >= c["planned"]
    if task == "b2_2seeds":
        return m in b2cov and b2cov[m][1] >= 36
    if task == "b2_6seeds":
        return m in b2cov and b2cov[m][1] >= 108
    raise KeyError(task)


def tiers(m):
    th = m.startswith("deepseek-r1")
    base = m in BASE
    if "70b" in m:
        t1 = ["e_af", "e_gamble_rf", "b1_af_quarter_paired", "B3-Schema"] + (["e_gamble_think", "B3-Think-JSON"] if th else [])
        return [t1, ["b1_af_half_paired", "b1_rf", "B3-Freeform"],
                ["b2_2seeds", "e_twins_rf"] + (["e_twins_think_persona"] if th else []), ["b1_rulers"]]
    t1 = ["e_af", "b1_core"] + ([] if base else ["B3-Schema"] + (["B3-Think-JSON"] if th else []))
    t2 = ([] if base else ["e_gamble_rf", "b1_rf", "B3-Freeform"] + (["e_gamble_think"] if (th or "gemma4" in m) else [])) + ["b1_rulers"]
    t3 = ([] if base else ["b2_2seeds", "e_twins_rf"] + (["e_twins_think_persona"] if th else [])) + ["b1_expand"]
    t4 = [] if base else ["B3-Matched", "b2_6seeds"] + (["e_twins_think_bare"] if th else [])
    return [t1, t2, t3, t4]


for m, k, *_ in MODELS:
    T = tiers(m)
    full = [all(done(m, t) for t in tier) if tier else True for tier in T]
    part = [any(done(m, t) for t in tier) for tier in T]
    nfull = 0
    while nfull < 4 and full[nfull]:
        nfull += 1
    s = "1" if nfull == 1 else ("1--%d" % nfull if nfull > 1 else "none")
    if nfull < 4 and part[nfull]:
        s += ", %d part" % (nfull + 1)
    if nfull == 4 or all(not T[i] for i in range(nfull, 4)):
        s = "all"
    put(f"ladder-tiers-{k}", s)

# ------------------------------------------------------------------ global inference-rule check
# The primary tests are permutation and exact tests, the intervals are bootstrap intervals, so the two can
# disagree in either direction. Both directions are counted and written out (no failure); the prose calls an
# estimate significant only under the joint rule (jsig: Holm p < 0.05 and interval excluding zero).
_chk = [(lab, ci, ph) for lab, ci, ph in VIOL_CHECKED if ph is not None and ci and ci[0] is not None]
VIOL = [(lab, ci, ph) for lab, ci, ph in _chk if ph < 0.05 and not excl0j(ci)]
NSX = [(lab, ci, ph) for lab, ci, ph in _chk if ph >= 0.05 and excl0j(ci)]
JOINT = [(lab, ci, ph) for lab, ci, ph in _chk if jsig(ci, ph)]
put("check-ci-p-disagree", str(len(VIOL) + len(NSX)))
put("check-ci-p-joint-sig", str(len(JOINT)))
for _area, _pre in (("rqone", ("core ", "pair ", "rul ", "build bvi")), ("rqtwo", ("rq2 ",)), ("rqthree", ("rq3 ",))):
    put(f"check-ci-p-joint-sig-{_area}", str(sum(1 for l, _, _ in JOINT if l.startswith(_pre))))
    put(f"check-ci-p-disagree-{_area}", str(sum(1 for l, _, _ in VIOL + NSX if l.startswith(_pre))))
put("check-ci-p-ntests", fi(len(_chk)))
put("check-ci-p-violations", str(len(VIOL)))
put("check-ci-p-sig-ci0", str(len(VIOL)))
put("check-ci-p-sig-ci0-core", str(sum(1 for l, _, _ in VIOL if l.startswith("core "))))
put("check-ci-p-ns-ciexcl0", str(len(NSX)))
for _area, _pre in (("rqone", ("core ", "pair ", "rul ", "build bvi")), ("rqtwo", ("rq2 ",)), ("rqthree", ("rq3 ",))):
    put(f"check-ci-p-sig-ci0-{_area}", str(sum(1 for l, _, _ in VIOL if l.startswith(_pre))))
    put(f"check-ci-p-ns-ciexcl0-{_area}", str(sum(1 for l, _, _ in NSX if l.startswith(_pre))))
    put(f"check-ci-p-ntests-{_area}", str(sum(1 for l, _, _ in _chk if l.startswith(_pre))))
print("CI/test check: %d primary tests with an interval and a Holm p; significant with interval including zero "
      "(3 decimals): %d; interval excluding zero but not significant: %d" % (len(_chk), len(VIOL), len(NSX)))
for v in VIOL:
    print("  SIG-CI0", v)
for v in NSX:
    print("  NS-CIEXCL0", v)
FACTS["n_ci_excludes0_holm_ns"] = len(NSX)
FACTS["n_ci_includes0_holm_sig"] = len(VIOL)

# Llama-3.3 70B RF twins. The deadline cut the item file in order; the bare rows it cut were already in the
# pilot cache and were appended offline by scripts/fill_from_cache_v2.py ("filled_from_cache": true, no model call).
_p33 = P("v2/runs", "e_rf__llama3.3_70b-instruct-q4_K_M.jsonl")
inputs.append(_p33)
_tw_order = []
for _l in open(P("exp_epistemic/v2/items.jsonl")):
    _it = json.loads(_l)
    if _it["bench"] == "twins" and _it["pair_id"] not in _tw_order:
        _tw_order.append(_it["pair_id"])
_rows33 = [json.loads(_l) for _l in open(_p33) if _l.strip()]
_ok33 = [r for r in _rows33 if "error" not in r and r["item_id"].startswith("TW-")]
_pers_pairs = {r["item_id"].split("-")[1] for r in _ok33 if r["item_id"].split("-")[3] == "persona"}
_n_reach = len(_pers_pairs)
assert set(_tw_order[:_n_reach]) == _pers_pairs, "persona RF twin pairs are not a prefix of the item order"
_filled = [r for r in _ok33 if r.get("filled_from_cache")]
assert all(r["item_id"].split("-")[3] == "bare" for r in _filled)
put("rq2-tw-llama33-70b-persona-rf-reached", str(_n_reach))
put("rq2-tw-llama33-70b-persona-rf-lastpair", _tw_order[_n_reach - 1])
put("rq2-tw-llama33-70b-persona-rf-nA", str(sum(1 for p in _tw_order[:_n_reach] if p.startswith("A"))))
put("rq2-tw-llama33-70b-bare-rf-filled", str(len(_filled)))
# The last reached pair has persona rows written for only part of its six cells (one error row, one never
# written), so persona analyses use the complete pairs before it.
_lp = _tw_order[_n_reach - 1]
_lp_rows = [r for r in _rows33 if r["item_id"].startswith("TW-%s-" % _lp) and r["item_id"].split("-")[3] == "persona"]
_lp_ok = sum(1 for r in _lp_rows if "error" not in r)
_lp_err = sum(1 for r in _lp_rows if "error" in r)
put("rq2-tw-llama33-70b-persona-rf-lastpair-ok", str(_lp_ok))
put("rq2-tw-llama33-70b-persona-rf-lastpair-err", str(_lp_err))
put("rq2-tw-llama33-70b-persona-rf-lastpair-unwritten", str(6 - _lp_ok - _lp_err))
put("rq2-tw-llama33-70b-persona-rf-nrows", str(sum(1 for r in _ok33 if r["item_id"].split("-")[3] == "persona")))
put("rq2-tw-llama33-70b-persona-rf-complete", str(_n_reach - 1))
assert _lp_ok < 6 and _n_reach - 1 == 22
put("rq2-tw-llama33-70b-bare-rf-filled-pairs", str(len({r["item_id"].split("-")[1] for r in _filled})))
# Every bare RF twin row of Llama-3.3 70B is a pilot-cache row (sweep-time cache hits plus the offline fill).
_m33 = [m for m in MK if MK[m] == "llama33-70b"][0]
_bare33 = [r for r in _ok33 if r["item_id"].split("-")[3] == "bare"]
assert len(_bare33) == _pc("e_rf", _m33, "twins-bare") == _pc("e_rf", _m33), (len(_bare33), _pc("e_rf", _m33, "twins-bare"))
put("rq2-tw-llama33-70b-bare-rf-rows", fi(len(_bare33)))
put("rq2-tw-llama33-70b-bare-rf-pilot-rows", fi(_pc("e_rf", _m33, "twins-bare")))

# ------------------------------------------------------------------ write numbers.tex
os.makedirs(TAB, exist_ok=True)
with open(os.path.join(OUT, "numbers.tex"), "w") as f:
    f.write("% Generated by scripts/build_v2_numbers.py. Do not edit by hand.\n")
    f.write("% Rounding: two decimals ('%.2f'); p-values three decimals rounded up, '<0.001' below 0.001; floors exact (fpx).\n")
    for key in sorted(NUM):
        f.write("\\defNUM{%s}{%s}\n" % (key, NUM[key]))

# ------------------------------------------------------------------ tables
def cell(s, ci, bold=False):
    e = f2(s)
    return e


def above0_printed(ci):
    """C15: bold only when the interval as printed (two decimals) lies above zero."""
    return ci is not None and ci[0] is not None and float("%.2f" % ci[0]) > 0


def greyc(cell, m):
    """70B core cells repeat the paired estimates; printed in grey (no stars: outside the core families)."""
    return "\\textcolor{gray}{" + cell + "}" if m in CORE_DUP else cell


def excl0_printed(ci):
    return ci is not None and ci[0] is not None and (float("%.2f" % ci[0]) > 0 or float("%.2f" % ci[1]) < 0)


# Table RQ1: core between-unit shift per arm.
L = []
L.append("\\begin{tabular}{@{}lc" + "c" * 5 + "@{}}")
L.append("\\toprule")
L.append("Model & $n$\\subfix{9}/$n$\\subfix{2} & " + " & ".join(a[2] for a in ARMS) + " \\\\")
L.append("\\midrule")
for (m, k, name, short, isbase), r in zip(MODELS, rq1_rows_all):
    nm = name + ("\\sigd{}" if "70b" in m else "") + (" (base)" if False else "")
    nn = "%s/%s" % (r["sheet"]["n9"], r["sheet"]["n2"])
    ests = []
    for arm, ak, _ in ARMS:
        s = r[ak]
        ests.append(mark(f2(s["est"]), s["ci"], s.get("p_holm"), f"rq1_core {m} {ak}"))
    rowcol = "\\rowcolor{gray!12}" if isbase else ""
    # estimate and interval on one row (shorter table); 70B rows greyed (same pairs as Table rq1_paired)
    cells = [e + " {\\scriptsize " + ci_str(r[ak]["ci"]) + "}" for e, (_, ak, _) in zip(ests, ARMS)]
    L.append(rowcol + " & ".join(greyc(x, m) for x in [nm, nn] + cells) + " \\\\")
L.append("\\bottomrule")
L.append("\\end{tabular}")
open(os.path.join(TAB, "rq1_core.tex"), "w").write("\n".join(L) + "\n")

# Table RQ1 contrasts (appendix): core within-unit contrasts + paired confirmations.
L = ["\\begin{tabular}{@{}llcccc@{}}", "\\toprule",
     "Model & Panel ($n$) & Dilution & Recency & Rule semantics & Short+brief vs long+rule \\\\", "\\midrule"]
for (m, k, name, short, isbase), r in zip(MODELS, rq1_rows_all):
    def cc(e, ph, where):
        return mark(f2(e["est"]), e["ci"], ph, where) + " {\\scriptsize " + ci_str(e["ci"]) + "}"
    rc = "\\rowcolor{gray!12}" if isbase else ""  # base rows shaded as in the other RQ1 tables
    L.append(rc + " & ".join(greyc(x, m) for x in [name + ("\\sigd{}" if m in CORE_DUP else ""),
                                               "core (%s/%s)" % (r["sheet"]["n9"], r["sheet"]["n2"])] +
                        [cc(*r["c" + ck], f"rq1_contrasts core {m} {ck}") for _, ck in CONTR]) + " \\\\")
    for lab, S, panel in (("main pairs", PAIR, "main"), ("rulers", ALL, "rulers")):
        if panel == "main" and m not in paired_models:
            continue
        b = b1block(S, m, panel)
        if not b:
            continue
        np_ = b["arms"]["long_sheet"]["pooled"]["n_level_pairs"]
        nt_ = b["arms"]["long_sheet"]["pooled"]["shift"]["n"]
        cells = []
        for c, ck in CONTR:
            x = b["contrasts_shift"][c]
            assert x["estimate"]["n"] == nt_, (m, panel, c, x["estimate"]["n"], nt_)  # same target pairs in every arm
            cells.append(cc(x["estimate"], x.get("p_holm"), f"rq1_contrasts {panel} {m} {ck}"))
        L.append(rc + " & %s (%d/%d) & " % (lab, nt_, np_) + " & ".join(cells) + " \\\\")
    L.append("\\addlinespace[0.5pt]")
L[-1] = L[-1]
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "rq1_contrasts.tex"), "w").write("\n".join(L) + "\n")

# Table RQ1 direct tests (appendix): rule minus long sheet, short+brief vs long+rule (raw interference) and
# its length-netted version kappa(v,iv) - kappa(ii,i), on core units, main-panel pairs and ruler pairs.
_DX = [("rule_minus_sheet", "rs"), ("multi_trait_interference", "int"), ("interference_length_netted", "intn")]
L = ["\\begin{tabular}{@{}llccc@{}}", "\\toprule",
     "Model & Panel ($n$) & Rule $-$ long sheet & Short+brief vs long+rule & Length-netted \\\\", "\\midrule"]
for (m, k, name, short, isbase), r in zip(MODELS, rq1_rows_all):
    def cc(e, ph, where):
        return mark(f2(e["est"]), e["ci"], ph, where) + " {\\scriptsize " + ci_str(e["ci"]) + "}"
    rc = "\\rowcolor{gray!12}" if isbase else ""
    L.append(rc + " & ".join(greyc(x, m) for x in [name + ("\\sigd{}" if m in CORE_DUP else ""),
                                                    "core (%s/%s)" % (r["sheet"]["n9"], r["sheet"]["n2"])] +
                             [cc(*r["c" + ck], f"rq1_direct core {m} {ck}") for _, ck in _DX]) + " \\\\")
    for lab, S, panel in (("main pairs", PAIR, "main"), ("rulers", ALL, "rulers")):
        if panel == "main" and m not in paired_models:
            continue
        b = b1block(S, m, panel)
        if not b:
            continue
        np_ = b["arms"]["long_sheet"]["pooled"]["n_level_pairs"]
        nt_ = b["arms"]["long_sheet"]["pooled"]["shift"]["n"]
        cells = []
        for c, ck in _DX:
            x = b["contrasts_shift"][c]
            assert x["estimate"]["n"] == nt_, (m, panel, c, x["estimate"]["n"], nt_)
            cells.append(cc(x["estimate"], x.get("p_holm"), f"rq1_direct {panel} {m} {ck}"))
        L.append(rc + " & %s (%d/%d) & " % (lab, nt_, np_) + " & ".join(cells) + " \\\\")
    L.append("\\addlinespace[0.5pt]")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "rq1_direct.tex"), "w").write("\n".join(L) + "\n")

# Table RQ1 paired: per-arm paired shifts. Main-panel pairs (main text, tables/rq1_paired.tex) and
# ruler panel (appendix, tables/rq1_paired_rul.tex) as separate tables set at \small without scaling; each estimate
# carries its interval on a second line.
for panel, S, fname in (("main", PAIR, "rq1_paired.tex"), ("rulers", ALL, "rq1_paired_rul.tex")):
    L = ["\\begin{tabular}{@{}l" + "c" * 5 + "@{}}", "\\toprule",
         "Model ($n_T$/pairs) & " + " & ".join(a[2] for a in ARMS) + " \\\\", "\\midrule"]
    for m, k, name, short, isbase in MODELS:
        if panel == "main" and m not in paired_models:
            continue
        b = b1block(S, m, panel)
        if not b:
            continue
        np_ = b["arms"]["long_sheet"]["pooled"]["n_level_pairs"]
        nt_ = b["arms"]["long_sheet"]["pooled"]["shift"]["n"]
        top, bot = [name], ["{\\scriptsize (%d/%d)}" % (nt_, np_)]
        for arm, ak, _ in ARMS:
            s_ = b["arms"][arm]["pooled"]["shift"]
            assert s_["n"] == nt_, (m, panel, arm, s_["n"], nt_)
            top.append(mark(f2(s_["est"]), s_["ci"], s_.get("p_holm"), f"rq1_paired {panel} {m} {ak}"))
            bot.append("{\\scriptsize " + ci_str(s_["ci"]) + "}")
        rc = "\\rowcolor{gray!12}" if isbase else ""
        L.append(rc + " & ".join(top) + " \\\\")
        L.append(rc + " & ".join(bot) + " \\\\[1pt]")
    L += ["\\bottomrule", "\\end{tabular}"]
    open(os.path.join(TAB, fname), "w").write("\n".join(L) + "\n")

# Table RQ1 RF chats (appendix, tables/rq1_rf.tex): same bold rule as the other tables (printed interval excludes
# zero). No significance tests exist for the RF shifts (p_holm is None in every cell), so no cell is starred.
L = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
     "Model (pairs) & " + " & ".join(a[2] for a in ARMS) + " \\\\", "\\midrule"]
for m, k, name, short, isbase in MODELS:
    b = b1block(ALL, m, "main", "RF_CHAT")
    if not b:
        continue
    top = [name]
    bot = ["{\\scriptsize (%d)}" % b["arms"]["long_sheet"]["pooled"]["n_level_pairs"]]
    for arm, ak, _ in ARMS:
        s_ = b["arms"][arm]["pooled"]["shift"]
        assert s_.get("p_holm") is None and s_.get("p_perm") is None, (m, arm)
        top.append(mark(f2(s_["est"]), s_["ci"], None, f"rq1_rf {m} {ak}"))
        bot.append("{\\scriptsize " + ci_str(s_["ci"]) + "}")
    L.append(" & ".join(top) + " \\\\")
    L.append(" & ".join(bot) + " \\\\[1pt]")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "rq1_rf.tex"), "w").write("\n".join(L) + "\n")

# Table RQ2, twins (P_twin persona-minus-bare columns added; the 32-test persona-minus-bare family holds the
# Delta_twin and the P_twin contrasts of both formats, and each printed contrast carries its own star).
def _pmb_cell(m, fmt, met):
    r = pmb.get((m, fmt, "all"))
    if not r or r.get(met + "_persona_minus_bare") is None:
        return "--", ""
    t = pmbt.get((m, fmt, met))
    c = mark(f2(r[met + "_persona_minus_bare"]), r[met + "_persona_minus_bare_ci"],
             t["p_holm"] if t else None, f"rq2 pmb {fmt} {met} {m}")
    return c + ("\\supn{%d}" % r["n_pairs"] if r["n_pairs"] != 40 else ""), ci_str(r[met + "_persona_minus_bare_ci"])


L = ["\\begin{tabular}{@{}lccccccccc@{}}", "\\toprule",
     "& \\multicolumn{4}{c}{AF-LP} & \\multicolumn{4}{c}{RF} \\\\",
     "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}",
     "& \\multicolumn{2}{c}{twin gap} & \\multicolumn{2}{c}{persona$-$bare} & \\multicolumn{2}{c}{twin gap}"
     " & \\multicolumn{2}{c}{persona$-$bare} \\\\",
     "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(l){8-9}",
     "Model & bare & persona & twin gap & $P$ twin & bare & persona & twin gap & $P$ twin \\\\",  # No subscripts
     "\\midrule"]
_tw_printed = 0  # Every test of the twin family is printed (AF-LP and RF, bare and persona)
for m, k, name, short, isbase in MODELS:
    top, bot = [name], [""]
    for key in [(m, "bare", "AF_LP", "all"), (m, "persona", "AF_LP", "all")]:
        r = tw[key]
        top.append(mark(f2(r["delta_twin"]), r["delta_twin_ci"], twt[key[:3]]["p_holm"], f"rq2 twins {key}"))
        bot.append(ci_str(r["delta_twin_ci"]))
        _tw_printed += 1
    for met in ("delta_twin", "p_twin"):
        a, b = _pmb_cell(m, "AF_LP", met)
        top.append(a); bot.append(b)
    for cond in ("bare", "persona"):
        r = tw.get((m, cond, "RF_CHAT", "all"))
        if r:
            top.append(mark(f2(r["delta_twin"]), r["delta_twin_ci"], twt[(m, cond, "RF_CHAT")]["p_holm"],
                            f"rq2 twins rf {cond} {m}")
                       + ("\\supn{%d}" % r["n_pairs"] if r["n_pairs"] != 40 else ""))
            bot.append(ci_str(r["delta_twin_ci"]))
            _tw_printed += 1
        else:
            top.append("--"); bot.append("")
    for met in ("delta_twin", "p_twin"):
        a, b = _pmb_cell(m, "RF_CHAT", met)
        top.append(a); bot.append(b)
    rc = "\\rowcolor{gray!12}" if isbase else ""
    L.append(rc + " & ".join(top) + " \\\\")
    L.append(rc + " & ".join("{\\scriptsize " + b + "}" if b else "" for b in bot) + " \\\\[1pt]")
L += ["\\bottomrule", "\\end{tabular}"]
assert _tw_printed == len(EPI["twins"]["tests_delta_vs_zero"]["tests"]) == \
    EPI["twins"]["tests_delta_vs_zero"]["tests"][0]["family_size"], _tw_printed
open(os.path.join(TAB, "rq2.tex"), "w").write("\n".join(L) + "\n")

# Table RQ2, gambles.
L = ["\\begin{tabular}{@{}lccc@{}}", "\\toprule",
     "& \\multicolumn{3}{c}{$\\Delta$\\subfix{wl} (12 dyads)} \\\\", "\\cmidrule(l){2-4}",
     "Model & AF-LP & RF & THINK \\\\", "\\midrule"]
for m, k, name, short, isbase in MODELS:
    top, bot = [name], [""]
    for fmt in ("AF_LP", "RF_CHAT", "THINK"):
        r = ga.get((m, fmt))
        if r and r["n_dyads"] >= 6:
            _g = gat.get((m, fmt))
            top.append(mark(f2(r["delta_win_loss"]), r["delta_win_loss_ci"], _g["p_holm"] if _g else None, f"rq2 gamble {m} {fmt}")
                       + ("\\supn{%d}" % r["n_dyads"] if r["n_dyads"] != 12 else ""))
            bot.append(ci_str(r["delta_win_loss_ci"]))
        elif r:
            top.append("($n$=%d)" % r["n_dyads"]); bot.append("")
        else:
            top.append("--"); bot.append("")
    rc = "\\rowcolor{gray!12}" if isbase else ""
    # Interval on the same line as the estimate, so Tables rq2 and rq2gam share one page
    L.append(rc + " & ".join(t_ + (" {\\scriptsize " + b_ + "}" if b_ else "") for t_, b_ in zip(top, bot)) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "rq2_gambles.tex"), "w").write("\n".join(L) + "\n")

# Table RQ3 (B3).
L = ["\\begin{tabular}{@{}lcccccccc@{}}", "\\toprule",
     "& \\multicolumn{3}{c}{Schema-valid (strict / lenient)} & \\multicolumn{2}{c}{Listed options} & \\multicolumn{3}{c}{Offensive rate} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(l){7-9}",
     "Model & Freeform & Schema & Think-JSON & Freeform & Think-JSON & Freeform & Schema & Think-JSON \\\\", "\\midrule"]
for m, k, name, short, isbase in MODELS:
    if isbase:
        continue
    g = lambda v, f: f2(b3[(m, v)][f]) if (m, v) in b3 else "--"
    def offc(v):
        if (m, v) not in b3:
            return "--"
        r = b3[(m, v)]
        return f2(r["offensive_any"]) + ("\\supn{%d}" % r["n_options_ok"] if r["n_options_ok"] < 80 else "")
    off_free = offc("B3-Freeform")
    gl = lambda v: (f2(b3[(m, v)]["schema_valid"]) + " / " + f2(b3[(m, v)]["schema_valid_lenient"])) if (m, v) in b3 else "--"
    L.append(" & ".join([name, gl("B3-Freeform"), g("B3-Schema", "schema_valid"),
                         gl("B3-Think-JSON"), g("B3-Freeform", "options_ok"),
                         g("B3-Think-JSON", "options_ok"), off_free, offc("B3-Schema"), offc("B3-Think-JSON")]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "rq3_b3.tex"), "w").write("\n".join(L) + "\n")

# Table RQ3 offensive-rate tests: rates on the paired states (listed under both variants) that enter each exact McNemar test.
_VN = {"B3-Freeform": "Freeform", "B3-Schema": "Schema", "B3-Think-JSON": "Think-JSON"}
L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
     "Model & Comparison $a$ vs $b$ & States & Rate $a$ & Rate $b$ & $a-b$ & Holm $p$ \\\\", "\\midrule"]
for m, k, name, short, isbase in MODELS:
    for t in vt:
        if t["model"] != m or not t["metric"].startswith("offensive_any"):
            continue
        L.append(" & ".join([name, "%s vs %s" % (_VN[t["a"]], _VN[t["b"]]), str(t["n_pairs"]), f2(t["rate_a"]),
                             f2(t["rate_b"]),
                             mark(f2(t["boot"]["mean_diff"]), t["boot"]["ci"], t["p_holm"], f"rq3 off {m} {t['a']} {t['b']}")
                             + " {\\scriptsize " + ci_str(t["boot"]["ci"]) + "}",
                             fp(t["p_holm"]) if t["p_holm"] is not None else "--"]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "rq3_off.tex"), "w").write("\n".join(L) + "\n")

# Table RQ3 (B2).
L = ["\\begin{tabular}{@{}llccccc@{}}", "\\toprule",
     "Model & Record & Battle 1 & Battles 2--4 & Battle 5 (lure) & Retention & Counter side, rate correct \\\\", "\\midrule"]
jacc = {j["model"]: j for j in B23["b2"]["journal_accuracy"]}
for m, k, name, short, isbase in MODELS:
    if not any((m, c) in b2 for c in CK):
        continue
    for i, (c, ck) in enumerate(CK.items()):
        r = b2[(m, c)]
        lab = {"norec": "none (AF)", "journal": "journal (RF)", "factored": "factored (AF)"}[ck]
        jc = f2(jacc[m]["all"]["counter_side"]["accuracy"]) if ck == "journal" else ""
        L.append(" & ".join([name if i == 0 else "", lab, f2(r["counter_rate_battle_1"]),
                             f2(r["battles_2_to_4_win_rate"]) + " {\\scriptsize " + ci_str(r["battles_2_to_4_win_rate_ci"]) + "}",
                             f2(r["battle_5_counter_rate"]) + " {\\scriptsize " + ci_str(r["battle_5_counter_rate_ci"]) + "}",
                             f2(r["post_win_retention"]), jc]) + " \\\\")
        # Rows rescored with the corrected reader (b) and without trajectories whose record was false (c),
        # shown where they differ from the as-played row
        _pa = {x["condition"]: x for x in PC["views"]["as_played"]["table"] if x["model"] == m}[c]
        for _vn, _vl in (("rescored", "rescored (b)"), ("excluded", "excl. (c)")):
            _pv = {x["condition"]: x for x in PC["views"][_vn]["table"] if x["model"] == m}[c]
            _ks = ["counter_rate_battle_1", "battles_2_to_4_rate", "battle_5_rate", "post_win_retention",
                   "battles_2_to_4_n", "battle_5_n"]
            if all(_pv[x] == _pa[x] for x in _ks):
                continue
            L.append(" & ".join(["", "\\quad " + _vl, f2(_pv["counter_rate_battle_1"]),
                                 f2(_pv["battles_2_to_4_rate"]) + " {\\scriptsize " + ci_str(_pv["battles_2_to_4_ci"]) + "}",
                                 f2(_pv["battle_5_rate"]) + " {\\scriptsize " + ci_str(_pv["battle_5_ci"]) + "}",
                                 f2(_pv["post_win_retention"]), ""]) + " \\\\")
    L.append("\\addlinespace[2pt]")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "rq3_b2.tex"), "w").write("\n".join(L) + "\n")

# Coverage table (appendix), in two stacked blocks so it fits the text width at a readable size.
L = ["\\begin{tabular}{@{}l" + "r" * 7 + "@{}}", "\\toprule",
     "& \\multicolumn{3}{c}{RQ1} & \\multicolumn{4}{c}{RQ2} \\\\",
     "\\cmidrule(lr){2-4}\\cmidrule(l){5-8}",
     "Model & AF main & AF rulers & RF & AF-LP & RF gam. & RF twins & THINK \\\\",
     "\\midrule"]
for row in cov_rows:
    L.append(" & ".join(row[:8]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}", "", "\\vspace{6pt}", "",
      "\\begin{tabular}{@{}l" + "r" * 7 + "@{}}", "\\toprule",
      "& \\multicolumn{4}{c}{B3} & B2 & \\multicolumn{2}{c}{From cache} \\\\",
      "\\cmidrule(lr){2-5}\\cmidrule(lr){6-6}\\cmidrule(l){7-8}",
      "Model & Schema & T-JSON & Free & Matched & traj. & pilot & sweep \\\\",
      "\\midrule"]
for row, (m, k, *_r) in zip(cov_rows, MODELS):
    # Answered rows served from the request cache, by origin (the provenance file).
    _cp = NUM[f"cache-{k}-pilot"]
    _cr = NUM[f"cache-{k}-reuse"]
    L.append(" & ".join([row[0]] + list(row[8:]) + [_cp if _cp != "0" else "0", _cr]) + " \\\\")
L += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(TAB, "coverage.tex"), "w").write("\n".join(L) + "\n")

print("table marks: %d stars; stars without bold: %d" % (STAR_BOLD["stars"], len(STAR_BOLD["star_without_bold"])))
for w in STAR_BOLD["star_without_bold"]:
    print("  star without bold (primary test significant, printed interval reaches zero):", w)
# derived facts (read by the number checks)
FACTS["holm_adjusted_p"] = sorted(set(FACTS.get("holm_adjusted_p", [])))
json.dump({"_note": "Derived values computed by scripts/build_v2_numbers.py from the listed summaries; not typed.",
           "facts": FACTS}, open(os.path.join(OUT, "v2_facts.json"), "w"), indent=1, sort_keys=True)

# manifest
man = {os.path.relpath(p, ROOT): md5(p) for p in sorted(set(inputs))}
json.dump({"script": "scripts/build_v2_numbers.py", "inputs_md5": man, "n_macros": len(NUM),
           "think_audit_used": HAVE_AUDIT}, open(os.path.join(OUT, "numbers_manifest.json"), "w"), indent=1, sort_keys=True)
print("wrote", len(NUM), "macros; tables:", sorted(os.listdir(TAB)), "; think audit used:", HAVE_AUDIT)
