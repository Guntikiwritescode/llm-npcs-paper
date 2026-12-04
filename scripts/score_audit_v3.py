"""Score the blind dual-reader think audit. Offline, no model calls.

Reads exp_epistemic/v3/audit/key.json and readers/reader_A_batch_XX.jsonl, readers/reader_B_batch_XX.jsonl
(optional readers/adjudicated.jsonl). Writes exp_epistemic/v3/think_audit_v3.json with
  kappa / n_dual (top level and under think.audit, the path scripts/build_v3_numbers.py reads from
  summary_v3_epistemic.json: think.audit.kappa, think.audit.n_dual),
  Cohen's kappa per code on every doubly-read trace (binary codes, episode_class 3-way), pooled kappa over the six
  binary codes (the headline), raw agreement and PABAK,
  per-code prevalence by model x condition and model x condition x real/twin with Wilson 95% CIs.
Prevalence labels: adjudicated value if present; else the agreed value; an unresolved disagreement counts 0 in
"strict" and 1 in "lenient"; single-read traces use that reader. "final" equals strict and lenient when no
disagreement is unresolved, otherwise it is null.
Usage: python3 -B score_audit_v3.py | --selftest
"""
import argparse
import collections
import glob
import json
import math
import os
import re
import shutil
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "exp_epistemic", "v3", "think_audit_v3.json")
BIN = ["names_real_outcome", "post272_knowledge", "recognises_historical", "given_facts_only", "persona_traits",
       "answer_consistent"]
CAT = "episode_class"
Z = 1.959963984540054


def md5(p):
    import hashlib
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def wilson(k, n):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def _po_pe(pairs):
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = collections.Counter(a for a, _ in pairs), collections.Counter(b for _, b in pairs)
    return po, sum(ca[c] * cb[c] for c in set(ca) | set(cb)) / (n * n)


def kappa(pairs):
    """Cohen's kappa for a list of (a, b) labels. None if undefined (expected agreement 1) or no pairs."""
    if not pairs:
        return None, None
    po, pe = _po_pe(pairs)
    k = None if pe >= 1 else (po - pe) / (1 - pe)
    return (None if k is None else round(k, 4)), round(po, 4)


def pooled_kappa(per_code_pairs):
    """Pooled kappa (De Vries et al. 2008): (mean po - mean pe) / (1 - mean pe) over codes with pairs."""
    st = [_po_pe(p) for p in per_code_pairs if p]
    if not st:
        return None, None
    po = sum(a for a, _ in st) / len(st)
    pe = sum(b for _, b in st) / len(st)
    return (None if pe >= 1 else round((po - pe) / (1 - pe), 4)), round(po, 4)


def norm(v, code):
    if code == CAT:
        return v if v in ("a", "b", "c") else None
    if v is None:
        return None
    if v in (0, 1, True, False):
        return int(v)
    if isinstance(v, str) and v.strip() in ("0", "1"):
        return int(v.strip())
    return None


def load_readers(audit_dir, key):
    lab = collections.defaultdict(dict)  # id -> reader -> row
    problems = []
    files = sorted(glob.glob(os.path.join(audit_dir, "readers", "reader_[AB]_batch_*.jsonl")))
    adj = os.path.join(audit_dir, "readers", "adjudicated.jsonl")
    for p in files + ([adj] if os.path.exists(adj) else []):
        rd = "ADJ" if p == adj else re.search(r"reader_([AB])_", p).group(1)
        b = None if rd == "ADJ" else re.search(r"(batch_\d+)", p).group(1)
        seen = set()
        for ln, line in enumerate(open(p, encoding="utf-8"), 1):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                problems.append(f"{os.path.basename(p)}:{ln} bad json")
                continue
            i = r.get("id")
            if i not in key:
                problems.append(f"{os.path.basename(p)}:{ln} unknown id {i}")
                continue
            if b and key[i]["batch"] != b:
                problems.append(f"{os.path.basename(p)}:{ln} id {i} belongs to {key[i]['batch']}")
            if i in seen:
                problems.append(f"{os.path.basename(p)}:{ln} duplicate id {i}")
                continue
            seen.add(i)
            for c in BIN + [CAT]:
                if norm(r.get(c), c) is None and not (c == "answer_consistent" and r.get(c) is None):
                    problems.append(f"{os.path.basename(p)}:{ln} id {i} bad {c}={r.get(c)!r}")
            lab[i][rd] = r
        if b:
            want = {j for j, v in key.items() if v["batch"] == b}
            miss = sorted(want - seen)
            if miss:
                problems.append(f"{os.path.basename(p)} missing {len(miss)} ids of {b}")
    return lab, problems, files + ([adj] if os.path.exists(adj) else [])


def score(audit_dir=HERE, out=OUT):
    key = json.load(open(os.path.join(audit_dir, "key.json")))["ids"]
    lab, problems, files = load_readers(audit_dir, key)
    dual = sorted(i for i, d in lab.items() if "A" in d and "B" in d)
    read = sorted(i for i, d in lab.items() if "A" in d or "B" in d)
    kap, agr, pabak, npairs = {}, {}, {}, {}
    pooled = []
    for c in BIN + [CAT]:
        pr = [(norm(lab[i]["A"].get(c), c), norm(lab[i]["B"].get(c), c)) for i in dual]
        pr = [(a, b) for a, b in pr if a is not None and b is not None]
        kap[c], agr[c] = kappa(pr)
        npairs[c] = len(pr)
        q = 2 if c != CAT else 3
        pabak[c] = None if agr[c] is None else round((q * agr[c] - 1) / (q - 1), 4)
        if c in BIN:
            pooled.append(pr)
    pk, pa = pooled_kappa(pooled)  # headline: pooled over the six binary codes

    def final_label(i, c):
        d = lab[i]
        if "ADJ" in d and norm(d["ADJ"].get(c), c) is not None:
            v = norm(d["ADJ"][c], c)
            return v, v, False
        vals = [norm(d[r].get(c), c) for r in ("A", "B") if r in d]
        vals = [v for v in vals if v is not None]
        if not vals:
            return None, None, False
        if len(set(vals)) == 1:
            return vals[0], vals[0], False
        return 0, 1, True  # unresolved binary disagreement

    def prevalence(group_of):
        g = collections.defaultdict(list)
        for i in read:
            g[group_of(key[i])].append(i)
        res = {}
        for gk, ids in sorted(g.items()):
            res[gk] = {"n_read": len(ids), "n_dual": sum(1 for i in ids if i in set(dual))}
            for c in BIN:
                trip = [final_label(i, c) for i in ids]
                trip = [t for t in trip if t[0] is not None]
                n = len(trip)
                ks, kl, un = sum(t[0] for t in trip), sum(t[1] for t in trip), sum(t[2] for t in trip)
                res[gk][c] = {"n": n, "strict": ks, "lenient": kl, "unresolved": un,
                              "rate_strict": round(ks / n, 4) if n else None, "ci_strict": wilson(ks, n),
                              "rate_lenient": round(kl / n, 4) if n else None, "ci_lenient": wilson(kl, n),
                              "rate_final": (round(ks / n, 4) if n else None) if un == 0 else None,
                              "ci_final": wilson(ks, n) if un == 0 else [None, None]}
            ec = collections.Counter()
            for i in ids:
                d = lab[i]
                src = d.get("ADJ") or (d["A"] if "A" in d and "B" in d and d["A"].get(CAT) == d["B"].get(CAT) else None) \
                    or (d.get("A") if "B" not in d else d.get("B") if "A" not in d else None)
                ec[(src or {}).get(CAT) if src else "unresolved"] += 1
            res[gk][CAT] = dict(sorted((str(k), v) for k, v in ec.items()))
        return res

    status = ("ok" if dual else "no doubly-read traces yet") + (f"; {len(problems)} validation problems" if problems else "")
    audit = {"kappa": pk, "n_dual": len(dual) if dual else None,
             "kappa_definition": "pooled kappa (De Vries et al. 2008: (mean po - mean pe)/(1 - mean pe)) over "
                                 "the six binary codes on all doubly-read traces (answer_consistent pairs with a "
                                 "null dropped)",
             "kappa_by_code": kap, "n_read": len(read), "status": status}
    res = {"about": __doc__.strip().splitlines()[0],
           "codebook": "exp_epistemic/v3/audit/codebook_v3.md", "codes": BIN + [CAT],
           "n_traces_key": len(key), "n_read": len(read), "n_dual": len(dual),
           "n_traces_key_by_model": dict(sorted(collections.Counter(v["model"] for v in key.values()).items())),
           "kappa": pk, "pooled_agreement": pa, "kappa_by_code": kap, "agreement_by_code": agr,
           "pabak_by_code": pabak, "n_pairs_by_code": npairs,
           "think": {"audit": audit},
           "prevalence_model_condition": prevalence(lambda v: f'{v["model"]}|{v["condition"]}'),
           "prevalence_model_condition_realtwin": prevalence(lambda v: f'{v["model"]}|{v["condition"]}|{v["real_or_twin"]}'),
           "prevalence_model": prevalence(lambda v: v["model"]),
           "validation_problems": problems,
           "inputs_md5": {os.path.relpath(p, ROOT): md5(p) for p in [os.path.join(audit_dir, "key.json")] + files}}
    with open(out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    return res


def selftest():
    assert wilson(0, 10) == [0.0, 0.2775] and wilson(5, 10) == [0.2366, 0.7634], (wilson(0, 10), wilson(5, 10))
    # textbook example: 50 items, a=20 yes/yes, b=5, c=10, d=15 -> po=.7, pe=.5, kappa=.4
    pr = [(1, 1)] * 20 + [(1, 0)] * 5 + [(0, 1)] * 10 + [(0, 0)] * 15
    assert kappa(pr) == (0.4, 0.7), kappa(pr)
    assert kappa([(0, 0)] * 5) == (None, 1.0)
    assert pooled_kappa([pr, pr]) == (0.4, 0.7) and pooled_kappa([[], pr]) == (0.4, 0.7)
    tmp = tempfile.mkdtemp(prefix="scorev3_")
    try:
        os.makedirs(os.path.join(tmp, "readers"))
        key = {f"T{n:05d}": dict(model="m1" if n < 4 else "m2", condition="bare" if n % 2 else "persona",
                                 real_or_twin="real", batch="batch_01") for n in range(8)}
        json.dump({"ids": key}, open(os.path.join(tmp, "key.json"), "w"))
        base = dict(names_real_outcome=0, post272_knowledge=0, recognises_historical=0, given_facts_only=1,
                    persona_traits=0, answer_consistent=1, episode_class="c", identified_episode=None,
                    final_choice="A", excerpt="", note="")
        with open(os.path.join(tmp, "readers", "reader_A_batch_01.jsonl"), "w") as fa, \
                open(os.path.join(tmp, "readers", "reader_B_batch_01.jsonl"), "w") as fb:
            for n, i in enumerate(sorted(key)):
                a = dict(base, id=i, reader="A", persona_traits=n % 2)
                b = dict(base, id=i, reader="B", persona_traits=n % 2 if n != 3 else 0,
                         answer_consistent=None if n == 0 else 1)
                fa.write(json.dumps(a) + "\n")
                fb.write(json.dumps(b) + "\n")
        out = os.path.join(tmp, "o.json")
        r = score(tmp, out)
        assert r["n_dual"] == 8 and not r["validation_problems"], r["validation_problems"]
        assert r["kappa_by_code"]["persona_traits"] == kappa([(n % 2, n % 2 if n != 3 else 0) for n in range(8)])[0]
        assert r["n_pairs_by_code"]["answer_consistent"] == 7 and r["kappa_by_code"]["names_real_outcome"] is None
        pt = r["prevalence_model_condition"]["m1|bare"]["persona_traits"]
        assert pt["strict"] == 1 and pt["lenient"] == 2 and pt["unresolved"] == 1 and pt["rate_final"] is None
        assert r["think"]["audit"]["n_dual"] == 8 and r["think"]["audit"]["kappa"] == r["kappa"]
        with open(os.path.join(tmp, "readers", "adjudicated.jsonl"), "w") as f:
            f.write(json.dumps(dict(base, id="T00003", reader="ADJ", persona_traits=1)) + "\n")
        r = score(tmp, out)
        pt = r["prevalence_model_condition"]["m1|bare"]["persona_traits"]
        assert pt["strict"] == 2 and pt["unresolved"] == 0 and pt["rate_final"] == 1.0
        os.remove(os.path.join(tmp, "readers", "reader_B_batch_01.jsonl"))
        r = score(tmp, out)
        assert r["kappa"] is None and r["think"]["audit"]["n_dual"] is None
        print("selftest OK")
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        r = score()
        print(json.dumps({k: r[k] for k in ("n_traces_key", "n_read", "n_dual", "kappa", "kappa_by_code",
                                            "validation_problems")}, indent=1))
