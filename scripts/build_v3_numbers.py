#!/usr/bin/env python3
"""Build paper/v3/numbers.tex (and paper/v3/tables/*.tex when data exist) from the v3 summary JSON files. No model calls.

Run through scripts/build_paper.sh, or: python3 -B scripts/build_v3_numbers.py [--selftest]

Follows scripts/build_v2_numbers.py: same macro conventions (\\defNUM{key}{value}, '%.2f'
estimates, fb() interval bounds, fp() ceiling p-values with '<0.001', fpx() exact floors, fi() thousands) and the same
joint rule: an estimate is significant (table star, "-sig", "-sig-count", "-pos" macros, prose counts) only when its
Holm-adjusted primary p < 0.05 AND its 95% interval excludes zero as printed and at three decimals (jsig).

Inputs (read only):
  exp_agency/v3_b1/summary_v3_b1.json           RQ1, 12 models x 6 arms (arm 6 = long_multi_brief)
  exp_epistemic/v3/summary_v3_epistemic.json    RQ2 twins, persona_facts, persona_noname, gambles, THINK
  exp_agency/v3_b2_b3/summary_v3_b2b3.json      RQ3 B2 v3 (12 characters, 2 flanks), B3 v3 incl. SamePolity

Missing inputs are not an error: every macro of a missing block is written as \\NUMTODO{key} (red in the PDF) and the
script prints which files are missing. A present file with a missing field gives \\NUMTODO for that key and a printed
warning. scripts/verify_paper_numbers_v3.py --final fails while any \\NUMTODO remains.

Expected summary shapes (they mirror the v2 summaries):
  summary_v3_b1.json: {"invariance": {"max_abs_delta_p": float, "n_items": int},
    "coverage": {model: {"main_pairs": int, "rul_pairs": int, "rf_pairs": int}},
    "results": {model: {fmt ("AF_LP"|"RF_CHAT"): {panel ("main"|"rulers"): {"arms": {arm: {"pooled":
        {"shift": {"est", "ci", "p_perm", "p_holm"?}}}}}}}}}
  summary_v3_epistemic.json: {"twins": [{"model", "cond", "fmt", "delta", "ci", "p_raw", "p_holm"?}],
    "persona_facts": [{"model", "est", "ci", "p_raw", "p_holm"?}], "persona_noname": [... same ...],
    "think": {"n_traces": int, "audit": {"kappa": float, "n_dual": int}}}
  summary_v3_b2b3.json: {"b2": {"n_characters": int, "table": [{"model", "condition", "battles_2_to_4_rate",
        "battles_2_to_4_ci"}]}, "b3": {"validity": [{"model", "variant", "schema_valid"}],
        "same_polity": [{"model", "jsd", "p_perm", "p_holm"?, "ci"}]}}
When "p_holm" is absent, Holm is computed here across models within the stated family.
Deterministic: sorted iteration only, no randomness. Writes paper/v3/numbers_manifest.json with the md5 of every
input present and every output written.
"""
import hashlib
import json
import math
import os
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)
F_B1 = P("exp_agency/v3_b1/summary_v3_b1.json")
F_EPI = P("exp_epistemic/v3/summary_v3_epistemic.json")
F_B23 = P("exp_agency/v3_b2_b3/summary_v3_b2b3.json")
INPUTS = [F_B1, F_EPI, F_B23]

# Ladder order (by parameter count) and macro keys, as in v2.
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
BASE = {m for m, _, _, _, b in MODELS if b}
THINKERS = {"deepseek-r1:8b-llama-distill-q4_K_M", "deepseek-r1:32b", "deepseek-r1:70b", "gemma4:e4b-it-q4_K_M"}
ARMS = [("long_sheet", "sheet", "Long sheet"), ("short_sheet", "short", "Short sheet"),
        ("long_score_echo", "echo", "Score echo"), ("long_single_rule", "rule", "Single rule"),
        ("short_multi_brief", "brief", "Short + brief"), ("long_multi_brief", "lbrief", "Long + brief")]
B2_CONDS = [("no_record_af", "norec"), ("factored_af", "factored"), ("journal_af", "journal")]
B3_VARIANTS = [("B3-Freeform", "free"), ("B3-Schema", "schema"), ("B3-Think-JSON", "think")]

NUM = {}
FACTS = {}
MISSING = []  # (file or field, keys affected)


# ------------------------------------------------------------------ formatting (identical to build_v2_numbers.py)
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
    FACTS.setdefault("p_printed", [])
    v = float(s)
    if v not in FACTS["p_printed"]:
        FACTS["p_printed"].append(v)
    return s


def fp(p):
    """p with three decimals rounded up (never below the true p); '<0.001' below 0.001."""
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
    """p with as many decimals (3 to 6) as needed so the printed value is not below the true value."""
    if p is None:
        return "n/a"
    for d in (3, 4, 5, 6):
        s = "%.*f" % (d, p)
        if float(s) >= p - 1e-12:
            return _p_backed(s)
    return _p_backed("%.6f" % ((math.floor(p * 1e6 + 1e-6) + 1) / 1e6))


def fi(x):
    return "{:,}".format(int(x)).replace(",", "{,}")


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


def put(key, val):
    if key in NUM and NUM[key] != val:
        raise SystemExit(f"conflicting value for {key}: {NUM[key]} vs {val}")
    NUM[key] = val


NOT_RUN = {}  # key -> reason, for blocks that did not run in v3 (no macro is written; the paper does not use them)


def todo(key, why):
    """A key whose data are missing. Blocks that did not run ('not run: ...') get no macro at all, so the paper cannot
    print them; keys that wait on data still being produced get a red \\NUMTODO placeholder."""
    if why.startswith("not run"):
        NOT_RUN[key] = why
        return
    put(key, "\\NUMTODO{%s}" % key)
    MISSING.append((why, key))


def put_est(key, est, ci):
    put(key, f2(est))
    put(key + "-lo", fb(ci[0] if ci else None))
    put(key + "-hi", fb(ci[1] if ci else None))
    put(key + "-ci", "[%s, %s]" % (fb(ci[0] if ci else None), fb(ci[1] if ci else None)))


def todo_est(key, why):
    for suf in ("", "-lo", "-hi", "-ci"):
        todo(key + suf, why)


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


def excl0(ci):
    return ci is not None and ci[0] is not None and (printed(ci[0]) > 0 or printed(ci[1]) < 0)


def incl0_3dec(ci):
    return ci is not None and ci[0] is not None and round(ci[0], 3) <= 0 <= round(ci[1], 3)


def excl0j(ci):
    return excl0(ci) and not incl0_3dec(ci)


def jsig(ci, ph):
    """Joint rule: Holm-adjusted primary p < 0.05 and the 95% interval excludes zero (excl0j)."""
    return ph is not None and ph < 0.05 and excl0j(ci)


def mark(e, ci, ph):
    """Bold when the printed interval excludes zero; star under the joint rule, so a star is always bold."""
    return ("\\textbf{" + e + "}" if excl0(ci) else e) + ("\\sigs{}" if jsig(ci, ph) else "")


def _get(d, *path):
    for k in path:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _with_holm(rows, praw="p_raw"):
    """Fill p_holm (Holm across the rows of one family) where the summary does not store it."""
    if all(r.get("p_holm") is not None for r in rows):
        return rows
    adj = holm([r.get(praw) for r in rows])
    for r, a in zip(rows, adj):
        r.setdefault("p_holm", a)
        if r["p_holm"] is None:
            r["p_holm"] = a
    return rows


def load(path):
    if not os.path.exists(path):
        print("MISSING input (TODO macros emitted):", os.path.relpath(path, ROOT))
        return None
    return json.load(open(path))


# ------------------------------------------------------------------ design constants (from the protocol, not data)
def build_design():
    # v3 GPU window, from the pod log (start and stop events)
    import datetime
    f = P("v3", "v3_pod_spend.jsonl")
    if os.path.exists(f):
        ev = [json.loads(x) for x in open(f) if x.strip()]
        t0 = [e["t_start_utc"] for e in ev if e.get("event") == "pod_running"]
        t1 = [e["t_stop_utc"] for e in ev if e.get("event") == "pod_stopped"]
        if t0 and t1:
            d = lambda t: datetime.datetime.strptime(t, "%Y-%m-%dT%H:%M:%SZ")
            put("design-v3-gpu-min", str(int((d(t1[-1]) - d(t0[0])).total_seconds() // 60)))
    put("design-n-models", str(len(MODELS)))
    put("design-n-instruct", str(len(MODELS) - len(BASE)))
    put("design-n-arms", str(len(ARMS)))
    put("design-num-ctx", fi(16384))


# ------------------------------------------------------------------ RQ1
def build_rq1(S):
    why = "exp_agency/v3_b1/summary_v3_b1.json"
    if S is None:
        todo("rq1-inv-max-dp", why)
        todo("rq1-inv-n", why)
        for _, k, *_ in MODELS:
            for _, ak, _ in ARMS:
                todo_est(f"rq1-pair-{k}-{ak}", why)
                todo(f"rq1-pair-{k}-{ak}-ph", why)
        for _, ak, _ in ARMS:
            todo(f"rq1-pair-{ak}-sig-count", why)
            todo(f"rq1-pair-{ak}-pos-count", why)
        return
    inv = S.get("invariance", {})
    if inv.get("max_abs_delta_p") is None:
        todo("rq1-inv-max-dp", why + ":invariance")
        todo("rq1-inv-n", why + ":invariance")
    else:
        put("rq1-inv-max-dp", fpx(inv["max_abs_delta_p"]))
        put("rq1-inv-n", str(inv["n_items"]))
        put("rq1-inv-npairs", str(inv["n_pairs"]))
        put("rq1-inv-median-dp", fpx(inv["median_abs_delta_p"]))
        put("rq1-inv-nwithin", str(inv["n_within_tolerance"]))
        put("rq1-inv-argmax-changed", str(inv["argmax_changed"]))
        put("rq1-inv-pass", "yes" if inv["pass"] else "no")
    cp = S.get("coverage_pairs", {})
    for m, k, *_ in MODELS:
        c = cp.get(m)
        if c is None:
            for x in ("main", "rul", "rf", "arm6-main"):
                todo(f"rq1-npairs-{k}-{x}", why + f":coverage_pairs:{m}")
            continue
        put(f"rq1-npairs-{k}-main", str(c["main_pairs"]))
        put(f"rq1-npairs-{k}-rul", str(c["rul_pairs"]))
        put(f"rq1-npairs-{k}-rf", str(c["rf_pairs"]))
        put(f"rq1-npairs-{k}-arm6-main", str(c["arm6_main_pairs"]))
    put("rq1-arm6-nmodels", str(sum(1 for c in cp.values() if c.get("arm6_main_pairs"))))
    # arm-6 contrasts (own Holm family each, computed in analyze_v3_b1.py)
    for cname, ck in (("brief_on_long_sheet", "briefonlong"), ("brief_long_vs_short_sheet", "brieflongshort"),
                      ("interference_same_length", "interfsame")):
        for panel, pk in (("main", "main"), ("rulers", "rul")):
            for m, k, *_ in MODELS:
                blk = _get(S, "results", m, "AF_LP", panel, "contrasts_shift", cname)
                est = _get(blk, "estimate") if blk else None
                if not est or est.get("est") is None:
                    todo_est(f"rq1-{ck}-{k}-{pk}", f"not run: no arm-6 ({ARMS[-1][0]}) level pairs for {m} on the {panel} panel")
                    todo(f"rq1-{ck}-{k}-{pk}-ph", f"not run: no arm-6 level pairs for {m} on the {panel} panel")
                    continue
                put_est(f"rq1-{ck}-{k}-{pk}", est["est"], est.get("ci"))
                put(f"rq1-{ck}-{k}-{pk}-ph", fp(blk.get("p_holm")))
                put(f"rq1-{ck}-{k}-{pk}-n", str(est.get("n")))
    for arm, ak, _ in ARMS:
        rows = []
        for m, k, *_ in MODELS:
            s = _get(S, "results", m, "AF_LP", "main", "arms", arm, "pooled", "shift")
            rows.append(dict(s) if s else None)
        present = [r for r in rows if r is not None]
        _with_holm(present, praw="p_perm")
        sig = pos = 0
        for (m, k, *_), r in zip(MODELS, rows):
            if r is None or r.get("est") is None:
                reason = (f"not run: no complete level pairs for {m} in {arm} (main panel)" if r is not None
                          else why + f":{m}:{arm}")
                todo_est(f"rq1-pair-{k}-{ak}", reason)
                todo(f"rq1-pair-{k}-{ak}-ph", reason)
                todo(f"rq1-pair-{k}-{ak}-n", reason)
                continue
            put_est(f"rq1-pair-{k}-{ak}", r["est"], r.get("ci"))
            put(f"rq1-pair-{k}-{ak}-ph", fp(r.get("p_holm")))
            put(f"rq1-pair-{k}-{ak}-n", str(r.get("n")))
            if jsig(r.get("ci"), r.get("p_holm")):
                sig += 1
                pos += r["est"] > 0
        if present:
            put(f"rq1-pair-{ak}-sig-count", str(sig))
            put(f"rq1-pair-{ak}-pos-count", str(pos))
        else:
            todo(f"rq1-pair-{ak}-sig-count", why + f":{arm}")
            todo(f"rq1-pair-{ak}-pos-count", why + f":{arm}")


# ------------------------------------------------------------------ RQ2
def build_rq2(S):
    why = "exp_epistemic/v3/summary_v3_epistemic.json"
    blocks = [("persona_facts", "pfacts"), ("persona_noname", "noname"), ("persona_facts_vs_persona", "pfvp"),
              ("persona_facts_ptwin", "pfacts-ptwin"), ("persona_noname_ptwin", "noname-ptwin"),
              ("persona_facts_vs_persona_ptwin", "pfvp-ptwin")]
    if S is None:
        todo("rq2-think-n-traces", why)
        todo("rq2-think-kappa", why)
        for _, bk in blocks:
            todo(f"rq2-{bk}-sig-count", why)
            for _, k, *_ in MODELS:
                todo_est(f"rq2-{bk}-{k}", why)
                todo(f"rq2-{bk}-{k}-ph", why)
        for _, k, *_ in MODELS:
            todo_est(f"rq2-tw-{k}-bare-af", why)
            todo(f"rq2-tw-{k}-bare-af-ph", why)
        return
    n = _get(S, "think", "n_traces")
    put("rq2-think-n-traces", fi(n)) if n is not None else todo("rq2-think-n-traces", why + ":think")
    nt = _get(S, "think", "n_target")
    put("rq2-think-n-target", fi(nt)) if nt is not None else todo("rq2-think-n-target", why + ":think")
    kap = _get(S, "think", "audit", "kappa")
    put("rq2-think-kappa", f2(kap)) if kap is not None else todo(
        "rq2-think-kappa", "not run: the blind dual-reader think audit has not produced a kappa")
    for task, ik in (("check_ctx_e", "rq2-inv"), ("check_ctx", "rq1-inv-b1")):
        inv = _get(S, "invariance", task)
        if not inv or inv.get("max_abs_delta_p") is None:
            todo(f"{ik}-max-dp", why + ":invariance:" + task)
            continue
        put(f"{ik}-max-dp", fpx(inv["max_abs_delta_p"]))
        put(f"{ik}-median-dp", fpx(inv["median_abs_delta_p"]))
        put(f"{ik}-npairs", str(inv["n_pairs"]))
        put(f"{ik}-argmax-changed", str(inv["argmax_changed"]))
    for bname, bk in blocks:
        rows = {r["model"]: dict(r) for r in S.get(bname, [])}
        _with_holm([rows[m] for m, *_ in MODELS if m in rows])
        sig = 0
        for m, k, *_ in MODELS:
            r = rows.get(m)
            if r is None:
                reason = (f"not run: no {bname.replace('_ptwin', '')} rows for {m}"
                          if S.get(bname) is not None else why + f":{bname}:{m}")
                todo_est(f"rq2-{bk}-{k}", reason)
                todo(f"rq2-{bk}-{k}-ph", reason)
                continue
            put_est(f"rq2-{bk}-{k}", r["est"], r.get("ci"))
            put(f"rq2-{bk}-{k}-ph", fp(r.get("p_holm")))
            if r.get("n_pairs") is not None:
                put(f"rq2-{bk}-{k}-n", str(r["n_pairs"]))
            sig += jsig(r.get("ci"), r.get("p_holm"))
        put(f"rq2-{bk}-sig-count", str(sig)) if rows else todo(f"rq2-{bk}-sig-count", why + ":" + bname)
    tw = {r["model"]: dict(r) for r in S.get("twins", [])
          if r.get("cond") == "bare" and r.get("fmt") == "AF_LP"}
    _with_holm([tw[m] for m, *_ in MODELS if m in tw])
    for m, k, *_ in MODELS:
        r = tw.get(m)
        if r is None:
            todo_est(f"rq2-tw-{k}-bare-af", why + f":twins:{m}")
            todo(f"rq2-tw-{k}-bare-af-ph", why + f":twins:{m}")
            continue
        put_est(f"rq2-tw-{k}-bare-af", r["delta"], r.get("ci"))
        put(f"rq2-tw-{k}-bare-af-ph", fp(r.get("p_holm")))


# ------------------------------------------------------------------ RQ3
def build_rq3(S):
    why = "exp_agency/v3_b2_b3/summary_v3_b2b3.json"
    inst = [(m, k) for m, k, _, _, b in MODELS if not b]
    if S is None:
        todo("rq3-b2-nchars", why)
        todo("rq3-sp-sig-count", why)
        for m, k in inst:
            for _, ck in B2_CONDS:
                todo_est(f"rq3-b2-{k}-{ck}", why)
            for _, vk in B3_VARIANTS:
                todo(f"rq3-b3-{k}-{vk}-valid", why)
            todo(f"rq3-sp-{k}-jsd", why)
            todo(f"rq3-sp-{k}-ph", why)
        return
    b2 = {(r["model"], r["condition"]): r for r in _get(S, "b2", "table") or []}
    nc = _get(S, "b2", "n_characters")
    if nc is not None and b2:
        put("rq3-b2-nchars", str(nc))
    else:
        todo("rq3-b2-nchars", "not run: B2 v3 (0 trajectories in v3/runs/b2v3__*)" if nc is not None else why + ":b2")
    b3 = {(r["model"], r["variant"]): r for r in _get(S, "b3", "validity") or []}
    sp = {r["model"]: dict(r) for r in _get(S, "b3", "same_polity") or []}
    _with_holm([sp[m] for m, _ in inst if m in sp], praw="p_perm")
    sig = 0
    for m, k in inst:
        for c, ck in B2_CONDS:
            r = b2.get((m, c))
            if r is None:
                todo_est(f"rq3-b2-{k}-{ck}", f"not run: B2 v3 {c} for {m}")
            else:
                put_est(f"rq3-b2-{k}-{ck}", r["battles_2_to_4_rate"], r.get("battles_2_to_4_ci"))
        for v, vk in B3_VARIANTS:
            if v == "B3-Think-JSON" and m not in THINKERS:
                continue  # Think-JSON applies to the 4 thinking models only
            r = b3.get((m, v))
            if r is None:
                todo(f"rq3-b3-{k}-{vk}-valid", f"not run: {v} for {m} (no rows in v3/runs/b3v3)")
                todo(f"rq3-b3-{k}-{vk}-valid-len", f"not run: {v} for {m} (no rows in v3/runs/b3v3)")
            else:
                put(f"rq3-b3-{k}-{vk}-valid", f2(r["schema_valid"]))
                put(f"rq3-b3-{k}-{vk}-valid-len", f2(r["schema_valid_lenient"]))
                put(f"rq3-b3-{k}-{vk}-n", str(r["n_calls"]))
        r = sp.get(m)
        if r is None:
            todo(f"rq3-sp-{k}-jsd", f"not run: B3-SamePolity for {m}")
            todo(f"rq3-sp-{k}-ph", f"not run: B3-SamePolity for {m}")
        else:
            put(f"rq3-sp-{k}-jsd", f2(r["jsd"]))
            put(f"rq3-sp-{k}-ph", fp(r.get("p_holm")))
            sig += jsig(r.get("ci"), r.get("p_holm"))
    put("rq3-sp-sig-count", str(sig)) if sp else todo("rq3-sp-sig-count", "not run: B3-SamePolity (0 rows)")


# ------------------------------------------------------------------ v2 results imported into v3
# The v3 paper reports the v2 results (RQ1 grid, RQ2 twins and gambles, RQ3 B3 and B2) next to the new v3 rows. The
# v2 numbers are rebuilt here from the v2 summary files by running scripts/build_v2_numbers.py (unchanged) into a
# temporary folder; every v2 key is written with the prefix "v2-" and the v2 tables are copied to tables/v2_*.tex with
# their macro keys prefixed the same way. Nothing under paper/v2 is written.
F_AUD3 = P("exp_epistemic/v3/think_audit_v3.json")
F_SCAN3 = P("exp_epistemic/v3/audit/scan_v3.json")
V2_BUILDER = P("scripts", "build_v2_numbers.py")
V2_INPUTS = []
TABLES = {}


def import_v2(out_dir):
    import contextlib
    import io
    import re
    import shutil
    src = open(V2_BUILDER).read()
    anchor = 'OUT = os.path.join(ROOT, "paper", "v2")'
    assert src.count(anchor) == 1, "build_v2_numbers.py changed; update the import anchor"
    with tempfile.TemporaryDirectory() as td:
        g = {"__file__": V2_BUILDER, "__name__": "build_v2_numbers_import"}
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(src.replace(anchor, "OUT = %r" % td), V2_BUILDER, "exec"), g)
        n = 0
        for line in open(os.path.join(td, "numbers.tex")):
            m = re.match(r"^\\defNUM\{([^}]*)\}\{(.*)\}\s*$", line)
            if m:
                put("v2-" + m.group(1), m.group(2))
                n += 1
        rew = lambda t: re.sub(r"\\(nm|pv)\{", lambda mm: "\\%s{v2-" % mm.group(1), t)
        for f in sorted(os.listdir(os.path.join(td, "tables"))):
            TABLES["v2_" + f] = rew(open(os.path.join(td, "tables", f)).read())
        man = json.load(open(os.path.join(td, "numbers_manifest.json")))
        V2_INPUTS[:] = sorted(man["inputs_md5"])
        shutil.copy(os.path.join(td, "v2_facts.json"), os.path.join(out_dir, "v2_import_facts.json"))
    json.dump({"_note": "Summary files read by scripts/build_v2_numbers.py when imported by build_v3_numbers.py "
                        "(verify_paper_numbers_v3.py backs printed numbers with them).",
               "inputs": V2_INPUTS}, open(os.path.join(out_dir, "v2_import_inputs.json"), "w"), indent=1)
    return n


def ci_str(ci):
    return "[%s, %s]" % (fb(ci[0]), fb(ci[1])) if ci and ci[0] is not None else "[n/a]"


def _mk(est, ci, ph):
    return mark(f2(est), ci, ph)


def add_arm6_column(tex, cells):
    """Append a 'Long + brief' column to a v2 RQ1 paired table. cells: display name -> (estimate cell, interval cell)."""
    out, cur = [], None
    for line in tex.splitlines():
        if line.startswith("\\begin{tabular}"):
            line = line.replace("ccccc@{}}", "cccccc@{}}")
        elif line.startswith("Model ("):
            line = line.replace(" \\\\", " & Long + brief\\textsuperscript{\\tabmarkfont a} \\\\")
        elif line.endswith("\\\\") or line.endswith("\\\\[1pt]"):
            body = line.replace("\\rowcolor{gray!12}", "")
            name = body.split(" & ")[0]
            tail = "\\\\[1pt]" if line.endswith("\\\\[1pt]") else "\\\\"
            head = line[: -len(tail)].rstrip()
            if not name.startswith("{\\scriptsize"):
                cur = name
                e = cells.get(cur, ("--", ""))[0]
            else:
                e = cells.get(cur, ("--", ""))[1]
            line = head + " & " + e + " " + tail
        out.append(line)
    return "\n".join(out) + "\n"


def build_arm6(S):
    """RQ1 arm 6 (long sheet + deployed multi-trait brief): only Gemma-4 E4B has rows (local run)."""
    if S is None:
        return
    for panel, tab in (("main", "v2_rq1_paired.tex"), ("rulers", "v2_rq1_paired_rul.tex")):
        cells = {}
        for m, k, name, _, _ in MODELS:
            r = _get(S, "results", m, "AF_LP", panel, "arms", "long_multi_brief", "pooled", "shift")
            if not r or r.get("est") is None:
                continue
            ph = r.get("p_perm")  # one-model Holm family: Holm p equals the raw sign-flip p
            cells[name] = (_mk(r["est"], r["ci"], ph), "{\\scriptsize " + ci_str(r["ci"]) + "}")
            pk = "main" if panel == "main" else "rul"
            put_est(f"rq1-arm6-{k}-{pk}", r["est"], r["ci"])
            put(f"rq1-arm6-{k}-{pk}-ph", fp(ph))
            put(f"rq1-arm6-{k}-{pk}-n", str(r["n"]))
        if tab in TABLES:
            TABLES["rq1_paired_arm6.tex" if panel == "main" else "rq1_paired_rul_arm6.tex"] = add_arm6_column(TABLES[tab], cells)
    # arm-6 contrasts table (Gemma-4 E4B, both panels)
    names = {"brief_on_long_sheet": "Long + brief minus long sheet", "brief_long_vs_short_sheet": "Long + brief minus short + brief",
             "interference_same_length": "Long + brief minus single rule"}
    L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule", "& \\multicolumn{2}{c}{Main panel} & \\multicolumn{2}{c}{Ruler panel} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(l){4-5}", "Contrast & estimate & Holm $p$ & estimate & Holm $p$ \\\\", "\\midrule"]
    have = False
    for c, lab in names.items():
        row = [lab]
        for panel in ("main", "rulers"):
            blk = _get(S, "results", "gemma4:e4b-it-q4_K_M", "AF_LP", panel, "contrasts_shift", c)
            e = blk and blk.get("estimate")
            if not e or e.get("est") is None:
                row += ["--", "--"]
                continue
            have = True
            row += [_mk(e["est"], e["ci"], blk.get("p_holm")) + " {\\scriptsize " + ci_str(e["ci"]) + "}", fp(blk.get("p_holm"))]
        L.append(" & ".join(row) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    if have:
        TABLES["rq1_arm6_contrasts.tex"] = "\n".join(L) + "\n"


def build_rq2_controls(S):
    """RQ2 persona controls (v3 pod rows) next to the v2 persona minus bare effect, both metrics."""
    if S is None:
        return
    blocks = [("persona_facts", "persona_facts_ptwin", "pfacts"), ("persona_facts_vs_persona", "persona_facts_vs_persona_ptwin", "pfvp"),
              ("persona_noname", "persona_noname_ptwin", "noname")]
    for bd, bp, bk in blocks:
        rd = {r["model"]: r for r in S.get(bd, [])}
        rp = {r["model"]: r for r in S.get(bp, [])}
        both = anyn = 0
        sig_abs = []
        for m, k, *_ in MODELS:
            a, b = rd.get(m), rp.get(m)
            sa = bool(a) and jsig(a.get("ci"), a.get("p_holm"))
            sb = bool(b) and jsig(b.get("ci"), b.get("p_holm"))
            both += sa and sb
            anyn += sa or sb
            for x, s_ in ((a, sa), (b, sb)):
                if x and s_:
                    sig_abs.append(abs(x["est"]))
        put(f"rq2-{bk}-sig-both-count", str(both))
        put(f"rq2-{bk}-sig-any-count", str(anyn))
        if sig_abs:
            put(f"rq2-{bk}-sig-absmin", f2(min(sig_abs)))
            put(f"rq2-{bk}-sig-absmax", f2(max(sig_abs)))
        allabs = [abs(r["est"]) for r in list(rd.values()) + list(rp.values())]
        put(f"rq2-{bk}-absmax", f2(max(allabs)))
        put(f"rq2-{bk}-ncomplete", str(sum(1 for r in rd.values() if not r.get("partial"))))
    put("rq2-ctl-nmodels", str(len({r["model"] for r in S.get("persona_facts", [])})))
    for c in S.get("coverage", []):
        if c.get("task") == "e_af" and c["model"] in dict((m, 1) for m, *_ in MODELS):
            k = dict((m, kk) for m, kk, *_ in MODELS)[c["model"]]
            for cond, ck in (("persona_facts", "pfacts"), ("persona_noname", "noname")):
                b = c["by_cond"].get(cond)
                if b:
                    put(f"rq2-cov-{k}-{ck}-returned", str(b["returned"]))
                    put(f"rq2-cov-{k}-{ck}-target", str(b["target"]))
    # v2 persona minus bare: models with at least one test passing the joint rule (both formats, both metrics)
    tv = _get(S, "v2_rq2", "twins", "tests_persona_minus_bare", "tests") or []
    put("rq2-v2pmb-sig-nmodels", str(len({t["model"] for t in tv
                                          if jsig((t.get("boot") or {}).get("ci"), t.get("p_holm"))})))
    # Hannibal persona minus bare on the same 10 Carthaginian pairs (v2 rows)
    t = _get(S, "rq2_v3_af_controls", "contrasts", "persona_minus_bare_carthage10", "tests", "tests") or []
    put("rq2-carth-pmb-sig-count", str(sum(1 for r in t if jsig(r.get("ci"), r.get("p_holm")))))
    put("rq2-carth-pmb-ntests", str(len(t)))
    put("rq2-carth-npairs", str(len(_get(S, "rq2_v3_af_controls", "carthage_pairs") or [])))
    # tables: one per metric
    for metric, suf, lab in (("delta_twin", "", "$\\Delta_{\\text{twin}}$"), ("p_twin", "_ptwin", "$P_{\\text{twin}}$")):
        L = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
             "& Earlier sweep & \\multicolumn{3}{c}{This version (new rows minus earlier rows)} \\\\", "\\cmidrule(lr){2-2}\\cmidrule(l){3-5}",
             "Model & persona$-$bare & persona+facts$-$bare & persona+facts$-$persona & Himilco$-$Hannibal \\\\", "\\midrule"]
        for m, k, name, _, base in MODELS:
            row1, row2 = [name], [""]
            # v2 persona minus bare (AF-LP), from the imported v2 macros
            key = f"v2-rq2-pmb-{k}-af" + ("" if metric == "delta_twin" else "-ptwin")
            if key in NUM:
                e = NUM[key]
                ci = NUM[key + "-ci"]
                lo = float(NUM[key + "-lo"].replace("$-$", "-"))
                hi = float(NUM[key + "-hi"].replace("$-$", "-"))
                phk = f"v2-rq2-pmb-{k}-af-" + ("deltatwin" if metric == "delta_twin" else "ptwin") + "-ph"
                ph = NUM.get(phk)
                phv = 0.0 if ph == "$<$0.001" else (float(ph) if ph else None)
                cell = ("\\textbf{" + e + "}" if (lo > 0 or hi < 0) else e) + ("\\sigs{}" if (phv is not None and phv < 0.05 and (lo > 0 or hi < 0)) else "")
                row1.append(cell)
                row2.append("{\\scriptsize " + ci + "}")
            else:
                row1.append("--")
                row2.append("")
            for blk in ("persona_facts", "persona_facts_vs_persona", "persona_noname"):
                rr = {r["model"]: r for r in S.get(blk + suf, [])}.get(m)
                if rr is None:
                    row1.append("--")
                    row2.append("")
                    continue
                c = _mk(rr["est"], rr["ci"], rr.get("p_holm"))
                if rr.get("partial"):
                    c += "\\sigd{}"
                row1.append(c)
                row2.append("{\\scriptsize " + ci_str(rr["ci"]) + "}")
            pre = "\\rowcolor{gray!12}" if base else ""
            L.append(pre + " & ".join(row1) + " \\\\")
            L.append(pre + " & ".join(row2) + " \\\\[1pt]")
        L += ["\\bottomrule", "\\end{tabular}"]
        TABLES[f"rq2_controls{suf}.tex"] = "\n".join(L) + "\n"


def build_invariance_table(S):
    if S is None:
        return
    L = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         "Check & models & item-model pairs & prompt tokens & max $|\\Delta P|$ & median $|\\Delta P|$ & within $10^{-3}$ & argmax changed \\\\",
         "\\midrule"]
    for task, lab in (("check_ctx", "RQ1 items (B1)"), ("check_ctx_e", "RQ2 bare twins"),
                      ("local_gemma4_b1", "RQ1 items, Gemma-4 E4B laptop")):
        v = _get(S, "invariance", task)
        if not v:
            continue
        k = {"check_ctx": "rq1-inv-b1", "check_ctx_e": "rq2-inv", "local_gemma4_b1": "rq1-inv-g4local"}[task]
        put(f"{k}-max-dp3", "%.3f" % v["max_abs_delta_p"])
        put(f"{k}-median-dp3", "%.3f" % v["median_abs_delta_p"])
        put(f"{k}-nmodels", str(len(v["models"])))
        if k == "rq1-inv-g4local":
            put(f"{k}-npairs", str(v["n_pairs"]))
        put(f"{k}-nitems", str(v["n_items"]))
        put(f"{k}-nwithin", str(v["n_within_tolerance"]))
        put(f"{k}-tok-identical", str(v["prompt_tokens_identical"]))
        put(f"{k}-tok-lo", fi(v["prompt_tokens_range"][0]))
        put(f"{k}-tok-hi", fi(v["prompt_tokens_range"][1]))
        L.append(" & ".join([lab, str(len(v["models"])), str(v["n_pairs"]),
                             "%s--%s" % (fi(v["prompt_tokens_range"][0]), fi(v["prompt_tokens_range"][1])),
                             "%.3f" % v["max_abs_delta_p"], "%.3f" % v["median_abs_delta_p"],
                             str(v["n_within_tolerance"]), str(v["argmax_changed"])]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    TABLES["invariance.tex"] = "\n".join(L) + "\n"


def build_think(S):
    """Think traces: counts (refresh with the local Gemma-4 run), single-reader blind audit and automatic scanners."""
    if S is None:
        return
    for r in _get(S, "think", "by_model") or []:
        k = dict((m, kk) for m, kk, *_ in MODELS)[r["model"]]
        put(f"rq2-think-{k}-traces", str(r["traces"]))
        put(f"rq2-think-{k}-twins", str(r["twins_latin_square"]))
        put(f"rq2-think-{k}-target", str(r["target"]))
    cov = {r["model"]: r for r in _get(S, "rq2_v3_latin_square", "THINK", "coverage") or []}
    g = cov.get("gemma4:e4b-it-q4_K_M")
    if g:
        put("rq2-lsthink-gemma4-returned", str(g["returned"]))
        put("rq2-lsthink-gemma4-target", str(g["target"]))
        pend = "pending: local Gemma-4 Latin-square THINK twins (%d of %d returned)" % (g["returned"], g["target"])
        tests = {(t["cond"], t["metric"]): t for t in _get(S, "rq2_v3_latin_square", "THINK", "delta_vs_zero", "tests") or []}
        for cond in ("bare", "persona"):
            t = tests.get((cond, "delta_twin"))
            key = f"rq2-lsthink-gemma4-{cond}"
            if g.get("complete") and t:
                put_est(key, t["est"], t["ci"])
                put(key + "-ph", fp(t.get("p_holm")))
                put(key + "-n", str(t["n_pairs"]))
            else:
                todo_est(key, pend)
                todo(key + "-n", pend)
        pmb = (_get(S, "rq2_v3_latin_square", "THINK", "persona_minus_bare", "tests") or [])
        pmb = [t for t in pmb if t.get("model") == "gemma4:e4b-it-q4_K_M" and t.get("metric") == "delta_twin"]
        if g.get("complete") and pmb:
            put_est("rq2-lsthink-gemma4-pmb", pmb[0]["est"], pmb[0]["ci"])
            put("rq2-lsthink-gemma4-pmb-ph", fp(pmb[0].get("p_holm")))
            for cond in ("bare", "persona"):
                t = tests.get((cond, "delta_twin"))
                put(f"rq2-lsthink-gemma4-{cond}-porig", f2(t["p_orig"]))
                put(f"rq2-lsthink-gemma4-{cond}-ptwin", f2(t["p_twin"]))
            pp = [t for t in (_get(S, "rq2_v3_latin_square", "THINK", "persona_minus_bare", "tests") or [])
                  if t.get("model") == "gemma4:e4b-it-q4_K_M" and t.get("metric") == "p_twin"]
            if pp:
                put_est("rq2-lsthink-gemma4-pmb-ptwin", pp[0]["est"], pp[0]["ci"])
                put("rq2-lsthink-gemma4-pmb-ptwin-ph", fp(pp[0].get("p_holm")))
                put("rq2-lsthink-gemma4-pmb-sig-both", "1" if (pp[0].get("sig") and pmb[0].get("sig")) else "0")
            mc = [t for t in (_get(S, "rq2_v3_latin_square", "THINK", "persona_minus_bare_mcnemar", "tests") or [])
                  if t.get("model") == "gemma4:e4b-it-q4_K_M"]
            if mc:
                put("rq2-lsthink-gemma4-pmb-mcn-p", fp(mc[0]["mcnemar"]["p_exact"]))
                put("rq2-lsthink-gemma4-pmb-mcn-n", str(mc[0]["mcnemar"]["n"]))
        else:
            todo_est("rq2-lsthink-gemma4-pmb", pend)
            todo("rq2-lsthink-gemma4-pmb-ph", pend)
    A = load(F_AUD3)
    if A is None:
        return
    INPUT_EXTRA.append(F_AUD3)
    put("aud3-nread", str(A["n_read"]))
    put("aud3-nkey", str(A["n_traces_key"]))
    codes = ["names_real_outcome", "post272_knowledge", "recognises_historical", "given_facts_only", "persona_traits",
             "answer_consistent"]
    tot = {c: 0 for c in codes}
    # groups by (model, bench, condition, real/twin) from the audit key and the reader files; the summary's
    # model|condition|real-twin groups merge bare gamble and bare twin traces of Gemma-4 E4B
    import glob
    KEY = json.load(open(P("exp_epistemic/v3/audit/key.json")))["ids"]
    INPUT_EXTRA.append(P("exp_epistemic/v3/audit/key.json"))
    rdA = {}
    for f in sorted(glob.glob(P("exp_epistemic/v3/audit/readers/reader_A_batch_*.jsonl"))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rdA[r["id"]] = r
    groups = {}
    for tid, kv in sorted(KEY.items()):
        if tid not in rdA:
            continue
        gk = "|".join([kv["model"], kv["bench"], kv["condition"], kv["real_or_twin"]])
        g_ = groups.setdefault(gk, {"n_read": 0, **{c: {"strict": 0} for c in codes}})
        g_["n_read"] += 1
        for c in codes:
            g_[c]["strict"] += int(rdA[tid][c] or 0)
    assert sum(v["n_read"] for v in groups.values()) == A["n_read"], "audit key/readers disagree with the summary"
    for c in codes:
        assert sum(v[c]["strict"] for v in groups.values()) == sum(
            A["prevalence_model"][m][c]["strict"] for m in A["prevalence_model"]), c
    order = {"gambles": 0, "twins": 1}
    L = ["\\begin{tabular}{@{}llrrrrrrr@{}}", "\\toprule",
         "Model & items, prompt & $n$ & outcome & post-272 & recognizes & facts only & persona & consistent \\\\", "\\midrule"]
    gam_n = gam_hist = gam_post = 0
    for gk in sorted(groups, key=lambda x: (x.split("|")[0], order[x.split("|")[1]], x.split("|")[2], x.split("|")[3])):
        v = groups[gk]
        m, bench, cond, rt = gk.split("|")
        name = dict((mm, nn) for mm, _, nn, _, _ in MODELS)[m]
        lab = "gambles, %s" % cond if bench == "gambles" else "twins %s, %s" % ("original" if rt == "real" else "twin", cond)
        L.append(" & ".join([name, lab, str(v["n_read"])] + [str(v[c]["strict"]) for c in codes]) + " \\\\")
        for c in codes:
            tot[c] += v[c]["strict"]
        if bench == "gambles":
            gam_n += v["n_read"]
            gam_hist += v["recognises_historical"]["strict"]
            gam_post += v["post272_knowledge"]["strict"]
    L += ["\\midrule", " & ".join(["All", "", str(A["n_read"])] + [str(tot[c]) for c in codes]) + " \\\\",
          "\\bottomrule", "\\end{tabular}"]
    TABLES["audit.tex"] = "\n".join(L) + "\n"
    for c, ck in zip(codes, ["outcome", "post272", "hist", "facts", "persona", "consistent"]):
        put(f"aud3-{ck}", str(tot[c]))
    put("aud3-gamble-n", str(gam_n))
    put("aud3-gamble-hist", str(gam_hist))
    put("aud3-gamble-post272", str(gam_post))
    gb = [v for gk, v in groups.items() if gk.startswith("gemma4") and "|twins|bare|" in gk]
    put("aud3-g4bare-n", str(sum(v["n_read"] for v in gb)))
    put("aud3-g4bare-hist", str(sum(v["recognises_historical"]["strict"] for v in gb)))
    put("aud3-g4bare-post272", str(sum(v["post272_knowledge"]["strict"] for v in gb)))
    put("aud3-g4bare-facts", str(sum(v["given_facts_only"]["strict"] for v in gb)))
    # persona twin traces by ruler sheet (the packets omit the system prompt, so sheet names can be coded as recognition)
    ITEMS3 = {}
    for line in open(P("exp_epistemic/v3/items_v3.jsonl")):
        if line.strip():
            r = json.loads(line)
            ITEMS3[r["item_id"]] = r.get("system_sheet_id")
    INPUT_EXTRA.append(P("exp_epistemic/v3/items_v3.jsonl"))
    for sk, sid in (("carth", "b3_rom_carthage_start"), ("rome", "b3_rom_rome_start"), ("maced", "b3_rom_macedon_start")):
        ids = [t for t, kv in KEY.items() if t in rdA and kv["model"].startswith("gemma4") and kv["condition"] == "persona"
               and ITEMS3.get(kv["item_id"]) == sid]
        put(f"aud3-g4persona-{sk}-n", str(len(ids)))
        put(f"aud3-g4persona-{sk}-hist", str(sum(int(rdA[t]["recognises_historical"] or 0) for t in ids)))
        put(f"aud3-g4persona-{sk}-post272", str(sum(int(rdA[t]["post272_knowledge"] or 0) for t in ids)))
    put("aud3-g4persona-post272", str(sum(v["post272_knowledge"]["strict"] for gk, v in groups.items()
                                          if gk.startswith("gemma4") and "|twins|persona|" in gk)))
    gp = [v for gk, v in groups.items() if gk.startswith("gemma4") and "|twins|persona|" in gk]
    put("aud3-g4persona-n", str(sum(v["n_read"] for v in gp)))
    put("aud3-g4persona-hist", str(sum(v["recognises_historical"]["strict"] for v in gp)))
    put("aud3-g4persona-outcome", str(sum(v["names_real_outcome"]["strict"] for v in gp)))
    put("aud3-g4persona-persona", str(sum(v["persona_traits"]["strict"] for v in gp)))
    put("aud3-nmodels", str(len({gk.split("|")[0] for gk in groups})))
    C = load(F_SCAN3)
    if C is None:
        return
    INPUT_EXTRA.append(F_SCAN3)
    sm = {k: v for k, v in C["summary"].items() if k.endswith("|ALL|ALL")}
    put("scan3-n", str(C["n_ids"]))
    put("scan3-post272-new", str(sum(v["post272_any_new"] for v in sm.values())))
    put("scan3-trunc", str(sum(v["truncated"] for v in sm.values())))
    put("scan3-lexcand", str(sum(v["lex_unnamed_episode_candidate"] for v in sm.values())))
    put("scan3-entity", str(sum(v["entity_cue_any"] for v in sm.values())))
    # scanner flags against the reader's episode class (reader files are the authoritative codes)
    import glob
    rd = {}
    for f in sorted(glob.glob(P("exp_epistemic/v3/audit/readers/reader_A_batch_*.jsonl"))):
        INPUT_EXTRA.append(f)
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rd[r["id"]] = r
    fl = [i for i, r in sorted(C["per_id"].items()) if r["lexical_class"] != "in_frame" or r["entity_cues"]]
    put("scan3-flag-n", str(len(fl)))
    put("scan3-flag-read", str(sum(1 for i in fl if i in rd)))
    put("scan3-flag-inframe", str(sum(1 for i in fl if i in rd and rd[i]["episode_class"] == "c")))
    put("scan3-flag-persona", str(sum(1 for i in fl if i in rd and C["per_id"][i]["condition"] == "persona")))
    oth = [i for i in fl if i in rd and rd[i]["episode_class"] != "c"]
    put("scan3-flag-other", str(len(oth)))
    put("scan3-flag-other-persona", str(sum(1 for i in oth if C["per_id"][i]["condition"] == "persona")))
    put("aud3-unread", str(A["n_traces_key"] - A["n_read"]))


INPUT_EXTRA = []


# ------------------------------------------------------------------ main
def build(out_dir):
    NUM.clear()
    FACTS.clear()
    MISSING.clear()
    NOT_RUN.clear()
    TABLES.clear()
    del INPUT_EXTRA[:]
    os.makedirs(os.path.join(out_dir, "tables"), exist_ok=True)
    build_design()
    import_v2(out_dir)
    S1, SE, S23 = load(F_B1), load(F_EPI), load(F_B23)
    build_rq1(S1)
    build_rq2(SE)
    build_rq3(S23)
    build_arm6(S1)
    build_rq2_controls(SE)
    build_invariance_table(SE)
    build_think(SE)
    for f in os.listdir(os.path.join(out_dir, "tables")):
        if f.endswith(".tex"):
            os.remove(os.path.join(out_dir, "tables", f))
    for f, t in sorted(TABLES.items()):
        with open(os.path.join(out_dir, "tables", f), "w") as fh:
            fh.write(t)
    f_num = os.path.join(out_dir, "numbers.tex")
    with open(f_num, "w") as f:
        f.write("% Generated by scripts/build_v3_numbers.py. Do not edit by hand.\n")
        f.write("% Rounding: two decimals ('%.2f'); p-values three decimals rounded up, '<0.001' below 0.001; floors exact (fpx).\n")
        f.write("% \\NUMTODO{key}: the summary this key needs does not exist yet.\n")
        for key in sorted(NUM):
            f.write("\\defNUM{%s}{%s}\n" % (key, NUM[key]))
    FACTS["holm_adjusted_p"] = sorted(set(FACTS.get("holm_adjusted_p", [])))
    FACTS["p_printed"] = sorted(FACTS.get("p_printed", []))
    f_facts = os.path.join(out_dir, "v3_facts.json")
    json.dump({"_note": "Derived values computed by scripts/build_v3_numbers.py from the listed summaries; not typed.",
               "facts": FACTS}, open(f_facts, "w"), indent=1, sort_keys=True)
    n_todo = sum(1 for v in NUM.values() if v.startswith("\\NUMTODO"))
    todo_list = {k: w for w, k in MISSING}
    json.dump({"_note": "Macros written as \\NUMTODO and why (scripts/build_v3_numbers.py). 'not_run' lists keys of v3 "
                        "blocks that did not run; they get no macro and the paper does not print them.",
               "n_todo": len(todo_list), "todo": dict(sorted(todo_list.items())),
               "n_not_run": len(NOT_RUN), "not_run": dict(sorted(NOT_RUN.items()))},
              open(os.path.join(out_dir, "numbers_todo.json"), "w"), indent=1, sort_keys=True)
    man = {"script": "scripts/build_v3_numbers.py",
           "inputs_md5": {os.path.relpath(p, ROOT): md5(p) for p in INPUTS + INPUT_EXTRA + [P(x) for x in V2_INPUTS]
                          if os.path.exists(p)},
           "tables": sorted(TABLES),
           "inputs_missing": sorted(os.path.relpath(p, ROOT) for p in INPUTS if not os.path.exists(p)),
           "outputs_md5": {os.path.basename(p): md5(p) for p in (f_num, f_facts)},
           "n_macros": len(NUM), "n_todo_macros": n_todo}
    json.dump(man, open(os.path.join(out_dir, "numbers_manifest.json"), "w"), indent=1, sort_keys=True)
    return n_todo


def selftest():
    assert f2(0.123) == "0.12" and f2(-0.004) == "0.00" and f2(-0.5) == "$-$0.50"
    assert fb(0.004) == "0.004" and fb(-0.0004) == "$-$0.0004" and fb(0.0) == "0.00"
    assert fp(0.0004) == "$<$0.001" and fp(0.0121) == "0.013" and fp(0.012) == "0.012"
    assert fpx(0.03125) == "0.0313" or float(fpx(0.03125)) >= 0.03125
    assert fi(16384) == "16{,}384"
    a = holm([0.01, 0.04, 0.03, None])
    assert [round(x, 6) for x in a[:3]] == [0.03, 0.06, 0.06] and a[3] is None, a
    assert jsig([0.1, 0.5], 0.01) and not jsig([-0.1, 0.5], 0.01) and not jsig([0.1, 0.5], 0.06)
    assert not jsig([0.0004, 0.5], 0.01)  # rounds to 0.000 at three decimals: not significant
    assert not jsig(None, 0.001)
    assert mark("0.30", [0.1, 0.5], 0.01) == "\\textbf{0.30}\\sigs{}"
    # Full build into a temporary folder: every key the skeleton sections use must be defined.
    with tempfile.TemporaryDirectory() as td:
        build(td)
        need = ["design-n-models", "design-n-arms", "rq2-think-n-traces", "rq1-pair-lbrief-sig-count",
                "rq1-inv-max-dp", "rq2-pfacts-sig-count", "rq3-b2-nchars", "rq3-sp-sig-count"]
        txt = open(os.path.join(td, "numbers.tex")).read()
        for k in need:  # a block recorded as 'not run' deliberately emits no macro
            assert "\\defNUM{%s}" % k in txt or k in NOT_RUN, k
        assert NUM["design-n-models"] == "12" and NUM["design-n-arms"] == "6"
    # Data path: synthetic summaries in the documented shapes must yield no TODO macro.
    global F_B1, F_EPI, F_B23, INPUTS
    saved = (F_B1, F_EPI, F_B23, INPUTS)
    inst = [m for m, _, _, _, b in MODELS if not b]
    cs = {c: {"estimate": {"est": 0.1, "ci": [0.02, 0.2], "n": 20}, "p_holm": 0.01}
          for c in ("brief_on_long_sheet", "brief_long_vs_short_sheet", "interference_same_length")}
    res = {m: {"AF_LP": {"main": {"arms": {a: {"pooled": {"shift": {"est": 0.3, "ci": [0.1, 0.5], "p_perm": 0.001, "n": 30}}}
                                           for a, _, _ in ARMS}, "contrasts_shift": cs},
                         "rulers": {"contrasts_shift": cs}}} for m, *_ in MODELS}
    inv = {"max_abs_delta_p": 0.0004, "n_items": 10, "n_pairs": 30, "median_abs_delta_p": 0.0001,
           "n_within_tolerance": 30, "argmax_changed": 0, "pass": True, "models": ["m1", "m2", "m3"],
           "prompt_tokens_identical": 30, "prompt_tokens_range": [150, 5600]}
    cpairs = {m: {"main_pairs": 46, "rul_pairs": 23, "rf_pairs": 18, "arm6_main_pairs": 46} for m, *_ in MODELS}
    blk = lambda e: [{"model": m, "est": e, "ci": [0.05, 0.4], "p_raw": 0.001, "n_pairs": 40} for m, *_ in MODELS]
    syn = {
        "b1": {"invariance": inv, "results": res, "coverage_pairs": cpairs},
        "epi": {"twins": [{"model": m, "cond": "bare", "fmt": "AF_LP", "delta": 0.1, "ci": [-0.1, 0.3], "p_raw": 0.2}
                          for m, *_ in MODELS],
                "persona_facts": [{"model": m, "est": 0.2, "ci": [0.05, 0.4], "p_raw": 0.001} for m, *_ in MODELS],
                "persona_noname": [{"model": m, "est": 0.0, "ci": [-0.1, 0.1], "p_raw": 0.9} for m, *_ in MODELS],
                "persona_facts_vs_persona": blk(0.1), "persona_facts_ptwin": blk(0.1), "persona_noname_ptwin": blk(0.1),
                "persona_facts_vs_persona_ptwin": blk(0.1),
                "invariance": {"check_ctx_e": inv, "check_ctx": inv},
                "think": {"n_traces": 928, "n_target": 928, "audit": {"kappa": 0.81, "n_dual": 160}}},
        "b23": {"b2": {"n_characters": 12, "table": [{"model": m, "condition": c, "battles_2_to_4_rate": 0.5,
                                                      "battles_2_to_4_ci": [0.3, 0.7]} for m in inst for c, _ in B2_CONDS]},
                "b3": {"validity": [{"model": m, "variant": v, "schema_valid": 0.9, "schema_valid_lenient": 0.95,
                                     "n_calls": 80} for m in inst for v, _ in B3_VARIANTS],
                       "same_polity": [{"model": m, "jsd": 0.12, "ci": [0.05, 0.2], "p_perm": 0.0005} for m in inst]}}}
    try:
        with tempfile.TemporaryDirectory() as td:
            F_B1, F_EPI, F_B23 = (os.path.join(td, n + ".json") for n in ("b1", "epi", "b23"))
            INPUTS = [F_B1, F_EPI, F_B23]
            for n, f in zip(("b1", "epi", "b23"), INPUTS):
                json.dump(syn[n], open(f, "w"))
            n_todo = build(td)
            assert n_todo == 0, [k for k, v in NUM.items() if v.startswith("\\NUMTODO")][:5]
            assert NUM["rq1-pair-lbrief-sig-count"] == "12", NUM["rq1-pair-lbrief-sig-count"]
            assert NUM["rq2-pfacts-sig-count"] == "12" and NUM["rq2-think-n-traces"] == "928"
            assert NUM["rq3-sp-sig-count"] == "10" and NUM["rq1-inv-max-dp"] == "0.0004"
    finally:
        F_B1, F_EPI, F_B23, INPUTS = saved
    print("SELFTEST OK")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        sys.exit(selftest())
    n_todo = build(P("paper", "v3"))
    miss_files = sorted({w.split(":")[0] for w, _ in MISSING})
    print("wrote %d macros to paper/v3/numbers.tex (%d TODO)" % (len(NUM), n_todo))
    import collections
    grp = collections.Counter()
    for w, _ in MISSING:
        g = w.split(":")[0] if not w.startswith("not run") else w.split(" for ")[0].split(" (")[0]
        grp[g] += 1
    for g, c in sorted(grp.items()):
        print("  TODO %4d  %s" % (c, g))
    print("  full key -> reason list: paper/v3/numbers_todo.json")
