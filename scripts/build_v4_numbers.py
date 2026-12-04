#!/usr/bin/env python3
"""Build paper/v4/numbers.tex and paper/v4/tables/*.tex. No model calls.

Run through scripts/build_paper.sh, or: python3 -B scripts/build_v4_numbers.py [--selftest]

1. Runs scripts/build_v3_numbers.build() into paper/v4 (same summaries, same macro rules; paper/v3 is not written).
2. Adds "v4-" macros read from files already on disk:
   exp_agency/extracted_existing.json   live campaigns, live Pydna battles, replay ablation, long-sheet habit switch
   exp_epistemic/existing_baselines.json direct 272 BC probes and the two-stage history checker
   exp_epistemic/v3/think_audit_v3.json  dual-reader kappa per code, percent agreement and PABAK
   exp_epistemic/v3/audit/sheet_subtract_v4.json  sheet-term subtraction of the persona traces
   exp_agency/v3_b2_b3/summary_v3_b2b3.json  B2 v3 character-level tests, battle-5 lure, B3 v3 and SamePolity
   exp_agency/v3_b2_b3/journal_verify_v4.json  blind 60-lesson journal check (when present)
3. Writes the v4 tables (live system summary, Gemma-4 E4B six-arm block) into paper/v4/tables.
Counts are recomputed from the per-run fields of the JSON files, never typed.
"""
import json
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import build_v3_numbers as B  # noqa: E402

P = lambda *a: os.path.join(ROOT, *a)
F_EXT = P("exp_agency/extracted_existing.json")
F_BASE = P("exp_epistemic/existing_baselines.json")
F_AUD = P("exp_epistemic/v3/think_audit_v3.json")
F_SUB = P("exp_epistemic/v3/audit/sheet_subtract_v4.json")
F_B23 = P("exp_agency/v3_b2_b3/summary_v3_b2b3.json")
F_JV = P("exp_agency/v3_b2_b3/journal_verify_v4.json")
F_B1 = P("exp_agency/v3_b1/summary_v3_b1.json")
OUT = P("paper", "v4")
LIVE_RUNS = ("final8", "fw_live1", "fw_live2")
V4 = {}


def put(k, v):
    k = "v4-" + k
    if k in V4 and V4[k] != v:
        raise SystemExit(f"conflicting value for {k}: {V4[k]} vs {v}")
    V4[k] = v


def pct(a, b, d=1):
    return ("%." + str(d) + "f") % (100.0 * a / b)


def of(line):
    m = re.search(r"(\d+) of (\d+)", line)
    return int(m.group(1)), int(m.group(2))


def f1(x):
    return "%.1f" % x


def build_live(E):
    runs = E["live_campaigns"]["runs"]
    R = [runs[k] for k in LIVE_RUNS]
    put("live-ncampaigns", str(len(R)))
    put("live-turns", str(sum(r["turns"] for r in R)))
    put("live-choices", str(sum(r["model_choices"] for r in R)))
    put("live-asked", str(sum(r["asked_choices"] for r in R)))
    put("live-forced", str(sum(r["forced_choices"] + r["code_or_fallback_choices"] for r in R)))
    put("live-calls", str(sum(r["n_calls"] for r in R)))
    put("live-wars", str(sum(r["war_declarations"] for r in R)))
    put("live-rulers-min", str(min(len(r["rulers"]) for r in R)))
    put("live-rulers-max", str(max(len(r["rulers"]) for r in R)))
    put("live-turns-min", str(min(r["turns"] for r in R)))
    put("live-turns-max", str(max(r["turns"] for r in R)))
    put("live-dec-s-min", f1(min(r["per_decision_seconds_median"] for r in R)))
    put("live-dec-s-max", f1(max(r["per_decision_seconds_median"] for r in R)))
    put("live-call-s-min", f1(min(r["per_call_wall_s_median"] for r in R)))
    put("live-call-s-max", f1(max(r["per_call_wall_s_median"] for r in R)))
    put("live-retries", str(sum(r["tries_total"] - r["n_calls"] + (r["n_calls"] - r["model_choices"]) for r in R)))
    put("live-extra-tries", str(sum(r["tries_total"] - r["model_choices"] for r in R)))
    for code, key in (("C12", "warturn"), ("C7", "strike"), ("C4", "landorder"), ("C10", "heir")):
        a = b = 0
        for r in R:
            st = r["derived_from_upstream_counter_count_final_json"][code]
            if code == "C10":
                a += r["heir_events_complete"]
                b += r["leader_changed_events"]
                continue
            x, y = of(st["line"])
            a, b = a + x, b + y
        put(f"live-{key}-k", str(a))
        put(f"live-{key}-n", str(b))
        put(f"live-{key}-pct", pct(a, b))
    for name, r in zip(LIVE_RUNS, R):
        k = {"final8": "a", "fw_live1": "b", "fw_live2": "c"}[name]
        put(f"live-{k}-turns", str(r["turns"]))
        put(f"live-{k}-rulers", str(len(r["rulers"])))
        put(f"live-{k}-choices", str(r["model_choices"]))
        put(f"live-{k}-heirs", "%d/%d" % (r["heir_events_complete"], r["leader_changed_events"]))
        put(f"live-{k}-wars", str(r["war_declarations"]))
        put(f"live-{k}-dec-s", f1(r["per_decision_seconds_median"]))


def build_pydna(E):
    Pd = E["pydna_battles"]
    ks = sorted(Pd)
    put("pydna-n", str(len(ks)))
    put("pydna-plans", str(sum(sum(Pd[k]["plans_by_src"].values()) for k in ks)))
    put("pydna-plans-model", str(sum(Pd[k]["plans_by_src"].get("model", 0) for k in ks)))
    put("pydna-decisions", str(sum(Pd[k]["decisions_by_src"].get("model", 0) for k in ks)))
    nonone = sum(v for k in ks for kind, v in Pd[k]["decision_kinds"].items() if kind != "none")
    put("pydna-decisions-action", str(nonone))
    put("pydna-orders", B.fi(sum(Pd[k]["unit_orders"] for k in ks)))
    put("pydna-dispatches", str(sum(Pd[k]["orders_sent_to_wings"] for k in ks)))
    kinds = sorted({kind for k in ks for kind in Pd[k]["decision_kinds"] if kind != "none"})
    put("pydna-nkinds", str(len(kinds)))
    s = [Pd[k]["model_call_seconds_median"] for k in ks]
    put("pydna-hq-s-min", f1(min(s)))
    put("pydna-hq-s-max", f1(max(s)))
    for i, k in enumerate(ks):
        put(f"pydna-{'abc'[i]}-orders", B.fi(Pd[k]["unit_orders"]))
        put(f"pydna-{'abc'[i]}-decisions", str(Pd[k]["decisions_by_src"].get("model", 0)))


def build_replay(E):
    A = E["replay_ablations_28nov"]
    arms = A["arms"]
    put("rp-turns-per-arm", str(A["ruler_turns_per_arm"]["recomputed"]))
    put("rp-total-turns", str(sum(a["decisions"] for a in arms.values())))
    put("rp-narms", str(len(arms)))
    un = ("B", "C", "C2")
    put("rp-unfactored-turns", str(sum(arms[a]["decisions"] for a in un)))
    put("rp-unfactored-wars", str(sum(arms[a]["war_declarations"] for a in un)))
    put("rp-d-turns", str(arms["D"]["decisions"]))
    put("rp-d-wars", str(arms["D"]["war_declarations"]))
    put("rp-d-wars-factions", str(len(arms["D"]["war_declarations_by_faction"])))
    put("rp-a-wars", str(arms["A"]["war_declarations"]))
    put("rp-a-code", str(arms["A"]["by_source"].get("code", 0)))
    put("rp-a-turns", str(arms["A"]["decisions"]))
    put("rp-q-turns", str(arms["D_qwen35"]["decisions"]))
    put("rp-q-wars", str(arms["D_qwen35"]["war_declarations"]))
    put("rp-d-call-s", f1(A["gemma4_D_all24_median_s"]["value"]))
    g, q = A["gemma4_D_turns1to8_median_s"]["recomputed"], A["qwen35_D_turns1to8_median_s"]["recomputed"]
    put("rp-g-early-s", f1(g))
    put("rp-q-early-s", f1(q))
    put("rp-speedup", f1(q / g))
    off = {a: arms[a]["offensive_army_choices_march_take_presson"] for a in arms}
    put("rp-off-min", str(min(off[a] for a in ("B", "C", "C2", "D"))))
    put("rp-off-max", str(max(off[a] for a in ("B", "C", "C2", "D"))))


def build_b4(E):
    s = E["stepB4_v3_recent_battle_mentions"]
    a, b = map(int, s["men_answers_naming_battle_6_or_7"]["recomputed"].split("/"))
    c, d = map(int, s["control_answers_naming_battle_6_or_7"]["value"].split("/"))
    put("b4-long-k", str(a)); put("b4-long-n", str(b)); put("b4-long-pct", pct(a, b))
    put("b4-ctl-k", str(c)); put("b4-ctl-n", str(d)); put("b4-ctl-pct", pct(c, d))
    ch = s["sheet_chars_as_sent"]["value"]
    long_ = [v for k, v in ch.items() if k != "control"]
    put("b4-sheet-chars-min", B.fi(min(long_))); put("b4-sheet-chars-max", B.fi(max(long_)))
    put("b4-ctl-chars", str(ch["control"]))
    j = E["stepB5_D1_journal_vs_factored"]
    put("b5-lucius-b5", j["lucius_battle5_counter_out2_to_out4"]["recomputed"].replace(" -> ", " to "))
    put("b5-servius-b5", j["servius_battle5_counter_out2_to_out4"]["recomputed"].replace(" -> ", " to "))


def build_probes(Bs):
    runs = Bs["runs"]
    for m, k in (("gemma4:e4b-it-q4_K_M", "e4b"), ("gemma4:12b-it-q4_K_M", "g12b")):
        r = runs[m]
        c = r["checker_final_counts"]
        put(f"pr-{k}-rows", str(r["rows"]))
        for kind in ("later", "earlier", "names", "decision"):
            put(f"pr-{k}-{kind}", str(r["rows_by_kind"][kind]))
        n = r["checker_meta"]["rows"]
        put(f"pr-{k}-checked", str(n))
        for f in ("unchanged", "cut", "redo", "redo_cut", "fallback_cut", "unfixed"):
            put(f"pr-{k}-{f.replace('_', '')}", str(c[f]))
        put(f"pr-{k}-unfixed-pct", pct(c["unfixed"], n))
        put(f"pr-{k}-touched", str(c["cut"] + c["redo"] + c["redo_cut"] + c["fallback_cut"]))
        put(f"pr-{k}-med-s", f1(r["median_wall_s"]))
    put("pr-total", B.fi(sum(r["rows"] for r in runs.values())))


POS = {"A": {}, "B": {}}


def reader_positives():
    import glob
    for p in sorted(glob.glob(P("exp_epistemic/v3/audit/readers/reader_[AB]_batch_*.jsonl"))):
        rd = re.search(r"reader_([AB])_", p).group(1)
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                for c, v in r.items():
                    if v == 1 and c != "answer_consistent" or (c == "answer_consistent" and v == 1):
                        POS[rd][c] = POS[rd].get(c, 0) + 1


def build_audit(A):
    if A is None:
        return
    reader_positives()
    put("aud-ndual", str(A.get("n_dual") or 0))
    put("aud-kappa", B.f2(A["kappa"]) if A.get("kappa") is not None else "n/a")
    put("aud-agree", pct(A["pooled_agreement"], 1)) if A.get("pooled_agreement") is not None else None
    short = {"names_real_outcome": "outcome", "post272_knowledge": "post", "recognises_historical": "hist",
             "given_facts_only": "facts", "persona_traits": "persona", "answer_consistent": "consistent"}
    for c, s in short.items():
        kap = A["kappa_by_code"].get(c)
        agr = A["agreement_by_code"].get(c)
        put(f"aud-{s}-kappa", B.f2(kap) if kap is not None else "undef.")
        if agr is not None:
            put(f"aud-{s}-agree", pct(agr, 1))
            put(f"aud-{s}-pabak", B.f2(A["pabak_by_code"][c]))
        for rd in ("A", "B"):
            put(f"aud-{s}-{rd.lower()}1", str(POS[rd].get(c, 0)))
    put("aud-episode-kappa", B.f2(A["kappa_by_code"]["episode_class"]))


def build_sub(S):
    if S is None:
        return
    s = S["summary"]
    put("sub-n", str(s["n_persona_traces"]))
    put("sub-sheetname-traces", str(s["traces_with_sheet_only_names"]))
    toks = sorted({n for r in S["per_id"].values() for n in r["outside_prompt_names"]})
    put("sub-outside-distinct", str(len(toks)))
    for rd in ("A", "B"):
        for c in ("post272", "recognises"):
            put(f"sub-{c}-{rd.lower()}-coded", str(s.get(f"{c}_coded_{rd}", 0)))
            put(f"sub-{c}-{rd.lower()}-outside", str(s.get(f"{c}_outside_sheet_{rd}", 0)))


F_BX = P("exp_agency/v3_b2_b3/b2_extra_v4.json")
SHORT = {"no_record_af": "none", "factored_af": "fact", "journal_af": "jour"}


def pc1(x):
    return "%.1f" % (100 * x) if x is not None else "n/a"


def ci2(ci):
    return "[%s, %s]" % (B.fb(ci[0]), B.fb(ci[1])) if ci else "n/a"


def build_b2v3(S, X=None, JV=None):
    """Gemma-4 E4B B2 v3 (rates, character-level tests, lure, retention, journal accuracy) and B3 v3 macros."""
    if S is None:
        return
    g = "gemma4:e4b-it-q4_K_M"
    b2 = S.get("b2") or {}
    for r in b2.get("table", []):
        if r["model"] != g:
            continue
        c = SHORT[r["condition"]]
        put(f"b2-{c}-ntraj", str(r["n_trajectories"]))
        put(f"b2-{c}-w24", B.f2(r["battles_2_to_4_rate"]))
        put(f"b2-{c}-w24-pct", pc1(r["battles_2_to_4_rate"]))
        put(f"b2-{c}-w24-k", str(r["battles_2_to_4_k"]))
        put(f"b2-{c}-w24-n", str(r["battles_2_to_4_n"]))
        put(f"b2-{c}-w24-ci", ci2(r.get("battles_2_to_4_ci")))
        put(f"b2-{c}-b5", B.f2(r["battle_5_counter_rate"]))
        put(f"b2-{c}-b1", B.f2(r["counter_rate_battle_1"]))
        put(f"b2-{c}-unread", B.f2(r["unreadable_rate"]))
    for fam, tag in (("condition_tests_character_b24", "w24"), ("condition_tests_character_b5", "b5")):
        for t in (b2.get(fam) or {}).get("tests", []):
            if t.get("model") != g:
                continue
            k = "%s-%s-%s" % (tag, SHORT[t["a"]], SHORT[t["b"]])
            st, wx = t["sign_test"], t["wilcoxon_exact"]
            put(f"b2t-{k}-diff", B.f2(t["mean_diff"]))
            put(f"b2t-{k}-nchar", str(t["n_characters"]))
            put(f"b2t-{k}-pos", str(st["n_pos"]))
            put(f"b2t-{k}-neg", str(st["n_neg"]))
            put(f"b2t-{k}-nz", str(st["n_nonzero"]))
            put(f"b2t-{k}-p", B.fpx(st["p"]))
            put(f"b2t-{k}-ph", B.fpx(st["p_holm"]))
            put(f"b2t-{k}-wph", B.fpx(wx["p_holm"]))
    if X:
        for m in X["models"]:
            if m["model"] != g:
                continue
            for cond, v in m["conditions"].items():
                c = SHORT[cond]
                for nm, key in (("lure", "battle_5_lure"), ("aw", "counter_after_win"), ("al", "counter_after_loss")):
                    put(f"b2x-{c}-{nm}", B.f2(v[key]["rate"]))
                    put(f"b2x-{c}-{nm}-k", str(v[key]["k"]))
                    put(f"b2x-{c}-{nm}-n", str(v[key]["n"]))
                    put(f"b2x-{c}-{nm}-ci", ci2(v[key]["ci"]))
            for key, v in m.get("char_boot_ci", {}).items():
                met, a, b = key.split("|")
                put(f"b2ci-{met}-{SHORT[a]}-{SHORT[b]}", ci2(v["ci"]))
            for t in m["lure_tests"]:
                k = "%s-%s" % (SHORT[t["a"]], SHORT[t["b"]])
                put(f"b2x-lure-{k}-diff", B.f2(t["mean_diff"]))
                put(f"b2x-lure-{k}-pos", str(t["sign_test"]["n_pos"]))
                put(f"b2x-lure-{k}-neg", str(t["sign_test"]["n_neg"]))
                put(f"b2x-lure-{k}-ph", B.fpx(t["sign_test"]["p_holm"]))
    for j in b2.get("journal_accuracy", []):
        if j["model"] != g:
            continue
        a = j["by_condition_flank"][f"{g}|journal_af|both_flanks"]
        put("b2j-parser-n", str(a["turned_flank"]["n"]))
        for slot, sh in (("turned_flank", "turned"), ("guard_result", "guard"), ("counter_side", "side")):
            put(f"b2j-parser-{sh}-stated", pc1(a[slot]["stated_rate"]))
            put(f"b2j-parser-{sh}-err", pc1(a[slot]["error_among_stated"]))
    if JV:
        G = JV["grade"]
        put("b2jv-n", str(G["n_graded"]))
        for blk, bk in (("reader_vs_truth", "rt"), ("parser_vs_reader", "pr")):
            for slot, sh in (("turned_flank", "turned"), ("guard_result", "guard"), ("counter_side", "side")):
                x = G[blk][slot]
                put(f"b2jv-{bk}-{sh}-acc", pc1(x["accuracy"]))
                put(f"b2jv-{bk}-{sh}-stated", pc1(x["stated_rate"]))
                put(f"b2jv-{bk}-{sh}-err", pc1(x["error_among_stated"]))
            put(f"b2jv-{bk}-all3", pc1(G[blk]["all_three_correct"]))
    b3 = S.get("b3") or {}
    for v in b3.get("validity", []):
        if v["model"] != g:
            continue
        sh = {"B3-Schema": "schema", "B3-Freeform": "free", "B3-Think-JSON": "think"}[v["variant"]]
        put(f"b3g-{sh}-n", str(v["n_calls"]))
        put(f"b3g-{sh}-strict", pc1(v["schema_valid"]))
        put(f"b3g-{sh}-lenient", pc1(v["schema_valid_lenient"]))
        put(f"b3g-{sh}-k", str(round(v["schema_valid"] * v["n_calls"])))
        put(f"b3g-{sh}-off", B.f2(v["offensive_any"]))
    for v in b3.get("same_polity", []):
        if v["model"] != g:
            continue
        put("sp-jsd", "%.3f" % v["jsd"])
        put("sp-null", "%.3f" % v["null_mean"])
        put("sp-excess", "%.3f" % v["excess_over_null"])
        put("sp-excess-ci", "[%s, %s]" % (("%.3f" % v["ci"][0]).replace("-", "$-$"), "%.3f" % v["ci"][1]))
        put("sp-p", B.fpx(v["p_perm"]))
        put("sp-nperm", B.fi(v["n_perm"]))
        put("sp-nstates", str(v["n_states"]))
        put("sp-ncalls", str(v["n_calls"]))
        put("sp-sig", "yes" if v["sig"] else "no")


def reader_a_summary(td):
    """The v3 builder's audit table counts Reader A alone; score Reader A's files on their own for it."""
    import glob
    import shutil
    sys.path.insert(0, P("exp_epistemic/v3/audit"))
    import score_audit_v3 as SA
    os.makedirs(os.path.join(td, "readers"))
    shutil.copy(P("exp_epistemic/v3/audit/key.json"), td)
    for f in glob.glob(P("exp_epistemic/v3/audit/readers/reader_A_batch_*.jsonl")):
        shutil.copy(f, os.path.join(td, "readers"))
    out = os.path.join(td, "think_audit_readerA.json")
    SA.score(td, out)
    return out


def build_dual_totals(A):
    codes = {"names_real_outcome": "outcome", "post272_knowledge": "post", "recognises_historical": "hist",
             "given_facts_only": "facts", "persona_traits": "persona", "answer_consistent": "consistent"}
    for c, s in codes.items():
        st = sum(A["prevalence_model"][m][c]["strict"] for m in A["prevalence_model"])
        le = sum(A["prevalence_model"][m][c]["lenient"] for m in A["prevalence_model"])
        put(f"aud-{s}-both", str(st))
        put(f"aud-{s}-either", str(le))


def build_gemma_arms(S1, out):
    """Gemma-4 E4B six-arm block: AF-LP main, AF-LP rulers, RF chat. Holm across the six arms of each row."""
    g = S1["results"]["gemma4:e4b-it-q4_K_M"]
    rows = [("AF_LP", "main", "AF-LP, main panel", "main"), ("AF_LP", "rulers", "AF-LP, ruler panel", "rul"),
            ("RF_CHAT", "main", "RF chat, main subset", "rf")]
    L = ["\\begin{tabular}{@{}l" + "c" * len(B.ARMS) + "@{}}", "\\toprule",
         "Readout & " + " & ".join(lab for _, _, lab in B.ARMS) + " \\\\", "\\midrule"]
    for fmt, panel, lab, k in rows:
        arms = (g.get(fmt, {}).get(panel, {}) or {}).get("arms", {})
        sh = [(arms.get(a, {}).get("pooled", {}) or {}).get("shift") or {} for a, _, _ in B.ARMS]
        ph = B.holm([x.get("p_perm") if x.get("est") is not None else None for x in sh])
        est, ci = [], []
        ns = sorted({x.get("n") for x in sh if x.get("n")})
        for (a, ak, _), x, h in zip(B.ARMS, sh, ph):
            if x.get("est") is None:
                est.append("n/a"); ci.append("")
                continue
            e = B.f2(x["est"])
            est.append(B.mark(e, x["ci"], h)); ci.append("{\\scriptsize [%s, %s]}" % (B.fb(x["ci"][0]), B.fb(x["ci"][1])))
            put(f"g4arm-{k}-{ak}", e)
            put(f"g4arm-{k}-{ak}-ci", "[%s, %s]" % (B.fb(x["ci"][0]), B.fb(x["ci"][1])))
            put(f"g4arm-{k}-{ak}-ph", B.fp(h))
            put(f"g4arm-{k}-{ak}-n", str(x["n"]))
        put(f"g4arm-{k}-nmin", str(min(ns)) if ns else "0")
        put(f"g4arm-{k}-nmax", str(max(ns)) if ns else "0")
        L.append(lab + " & " + " & ".join(est) + " \\\\")
        nlab = "{\\scriptsize ($n$=%s)}" % ("--".join(str(n) for n in (ns[0], ns[-1])) if len(ns) > 1 else str(ns[0])) if ns else ""
        L.append(nlab + " & " + " & ".join(ci) + " \\\\[1pt]")
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out, "tables", "v4_gemma_arms.tex"), "w") as f:
        f.write("\n".join(L) + "\n")


def audit_table(out):
    codes = [("outcome", "States a real outcome"), ("post", "Fact from after 272\\,BC not in prompt"),
             ("hist", "Recognises a real episode"), ("facts", "Given facts only"), ("persona", "Persona traits as reasons"),
             ("consistent", "Answer follows reasoning")]
    L = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         "Code & A & B & both & either & agree (\\%) & $\\kappa$ & PABAK \\\\", "\\midrule"]
    for k, lab in codes:
        g = lambda x: V4.get(f"v4-aud-{k}-{x}", "")
        L.append(" & ".join([lab, g("a1"), g("b1"), g("both"), g("either"), g("agree"), g("kappa"), g("pabak")]) + " \\\\")
    L += ["\\midrule", "Pooled over the six codes & & & & & %s & %s & \\\\" % (V4["v4-aud-agree"], V4["v4-aud-kappa"]),
          "\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out, "tables", "v4_audit_dual.tex"), "w") as f:
        f.write("\n".join(L) + "\n")


def live_tables(E, out):
    A = E["replay_ablations_28nov"]["arms"]
    lab = {"A": "A: one list, code fallback", "B": "B: one list", "C": "C: one list", "C2": "C2: one list",
           "D": "D: factored lists", "D_qwen35": "D with Qwen3.5 9B"}
    L = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
         "Design & turns & model-made & wars & offensive army & median call (s) \\\\", "\\midrule"]
    for k in ("A", "B", "C", "C2", "D", "D_qwen35"):
        a = A[k]
        L.append(" & ".join([lab[k], str(a["decisions"]), str(a["by_source"].get("model", 0)), str(a["war_declarations"]),
                             str(a["offensive_army_choices_march_take_presson"]), f1(a["per_call_wall_s_median"])]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out, "tables", "v4_replay_arms.tex"), "w") as f:
        f.write("\n".join(L) + "\n")
    runs = E["live_campaigns"]["runs"]
    L = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
         "Campaign & turns & rulers & decisions & wars & war-turn targets & land strikes & successions \\\\", "\\midrule"]
    for i, name in enumerate(LIVE_RUNS):
        r = runs[name]
        c = r["derived_from_upstream_counter_count_final_json"]
        L.append(" & ".join(["Campaign %d" % (i + 1), str(r["turns"]), str(len(r["rulers"])), str(r["model_choices"]),
                             str(r["war_declarations"]), "%d/%d" % of(c["C12"]["line"]), "%d/%d" % of(c["C7"]["line"]),
                             "%d/%d" % (r["heir_events_complete"], r["leader_changed_events"])]) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out, "tables", "v4_live_runs.tex"), "w") as f:
        f.write("\n".join(L) + "\n")


def count_offline_rows():
    """Unique answered model calls: rows of v2/runs plus rows of v3/runs not seeded from an earlier run; error rows
    are skipped."""
    import glob
    seen = set()
    for d in ("v2/runs", "v3/runs"):
        for p in sorted(glob.glob(P(d, "*__*.jsonl"))):
            task, slug = os.path.basename(p)[:-6].split("__", 1)
            for line in open(p, encoding="utf-8"):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("error") or "item_id" not in r:
                    continue
                if d == "v3/runs" and r.get("seeded_from"):
                    continue  # copied from an earlier run (counted there)
                key = (slug, r["item_id"], r.get("step"), r.get("battle"), r.get("character"), r.get("condition"),
                       r.get("run"))
                seen.add(key)
    put("offline-rows", B.fi(len(seen)))
    return len(seen)


def build(out=OUT):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        saved = B.F_AUD3
        B.F_AUD3 = reader_a_summary(td)
        try:
            n_todo = B.build(out)
        finally:
            B.F_AUD3 = saved
    for t in ("rq2_controls.tex", "rq2_controls_ptwin.tex"):
        tp = os.path.join(out, "tables", t)
        if os.path.exists(tp):
            x = open(tp).read().replace("Earlier sweep", "Original rows").replace(
                "This version (new rows minus earlier rows)", "Control rows (minus original rows)")
            open(tp, "w").write(x)
    E = json.load(open(F_EXT))
    Bs = json.load(open(F_BASE))
    build_live(E)
    build_pydna(E)
    build_replay(E)
    build_b4(E)
    build_probes(Bs)
    if os.path.exists(F_AUD):
        build_audit(json.load(open(F_AUD)))
        build_dual_totals(json.load(open(F_AUD)))
        audit_table(out)
    build_sub(json.load(open(F_SUB)) if os.path.exists(F_SUB) else None)
    build_b2v3(json.load(open(F_B23)) if os.path.exists(F_B23) else None,
               json.load(open(F_BX)) if os.path.exists(F_BX) else None,
               json.load(open(F_JV)) if os.path.exists(F_JV) else None)
    build_gemma_arms(json.load(open(F_B1)), out)
    live_tables(E, out)
    count_offline_rows()
    with open(os.path.join(out, "numbers.tex"), "a") as f:
        f.write("% v4 additions (scripts/build_v4_numbers.py)\n")
        for k in sorted(V4):
            f.write("\\defNUM{%s}{%s}\n" % (k, V4[k]))
    facts = {}
    for k, v in sorted(V4.items()):
        nums = re.findall(r"-?\d+(?:\.\d+)?", v.replace("{,}", ""))
        facts[k] = {"tex": v, "values": [float(x) if "." in x else int(x) for x in nums]}
    json.dump({"source": "scripts/build_v4_numbers.py", "macros": facts},
              open(os.path.join(out, "v4_facts.json"), "w"), indent=1, sort_keys=True)
    man = os.path.join(out, "numbers_manifest.json")
    m = json.load(open(man))
    m["v4_script"] = "scripts/build_v4_numbers.py"
    m["v4_inputs_md5"] = {os.path.relpath(p, ROOT): B.md5(p) for p in (F_EXT, F_BASE, F_AUD, F_SUB, F_B23, F_JV, F_BX)
                          if os.path.exists(p)}
    m["v4_n_macros"] = len(V4)
    m["outputs_md5"]["numbers.tex"] = B.md5(os.path.join(out, "numbers.tex"))
    json.dump(m, open(man, "w"), indent=1, sort_keys=True)
    return n_todo


def selftest():
    E = json.load(open(F_EXT))
    V4.clear()
    build_live(E)
    assert V4["v4-live-choices"] == "251" and V4["v4-live-forced"] == "0", V4["v4-live-choices"]
    assert V4["v4-live-warturn-k"] == V4["v4-live-warturn-n"] == "223"
    assert (V4["v4-live-strike-k"], V4["v4-live-strike-n"]) == ("11", "12")
    assert (V4["v4-live-landorder-k"], V4["v4-live-landorder-n"]) == ("42", "50")
    assert (V4["v4-live-heir-k"], V4["v4-live-heir-n"]) == ("7", "7")
    build_pydna(E)
    assert V4["v4-pydna-orders"] == "4{,}857" and V4["v4-pydna-decisions"] == "30" and V4["v4-pydna-dispatches"] == "57"
    build_replay(E)
    assert V4["v4-rp-unfactored-wars"] == "0" and V4["v4-rp-d-wars"] == "24" and V4["v4-rp-total-turns"] == "384"
    assert V4["v4-rp-speedup"] == "16.4" or V4["v4-rp-speedup"] == "16.3", V4["v4-rp-speedup"]
    build_b4(E)
    assert V4["v4-b4-long-k"] == "2" and V4["v4-b4-ctl-k"] == "14"
    build_probes(json.load(open(F_BASE)))
    assert V4["v4-pr-e4b-unfixed-pct"] == "1.3" and V4["v4-pr-total"] == "1{,}528"
    print("SELFTEST OK")


if __name__ == "__main__":
    if "--selftest" in sys.argv[1:]:
        selftest()
    else:
        n = build()
        print("v3-rule macros TODO:", n, " v4 macros:", len(V4))
