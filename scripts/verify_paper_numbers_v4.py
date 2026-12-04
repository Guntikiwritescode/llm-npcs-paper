#!/usr/bin/env python3
"""Runs the paper/v3 audit (scripts/verify_paper_numbers_v3.py) on paper/v4, with the v4 inputs added.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/verify_paper_numbers_v4.py [--final] [--selftest]
  --final  also fail on \\NUMTODO, \\todo{...}, [TBD], \\nocite{*} and a leftover pending.tex include
Besides sections/ and tables/, it scans tables_v4/ and checks that every \\nm{key} used in the text is defined.
"""
import glob
import json
import os
import re
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_paper_numbers_v3 as V  # noqa: E402

ROOT = V.ROOT
PAPER_DIR = os.path.join(ROOT, "paper", "v4")
V4_EXTRA = [
    "paper/v4/v3_facts.json",
    "paper/v4/v2_import_facts.json",
    "paper/v4/v4_facts.json",
    "exp_agency/extracted_existing.json",
    "exp_epistemic/existing_baselines.json",
    "exp_epistemic/v3/audit/sheet_subtract_v4.json",
    "exp_agency/v3_b2_b3/journal_verify_v4.json",
    "exp_agency/v3_b2_b3/b2_extra_v4.json",
]


def summaries():
    s = [x for x in V.V3_SUMMARIES if not x.startswith("paper/v3/")]
    lst = os.path.join(PAPER_DIR, "v2_import_inputs.json")
    if os.path.exists(lst):
        s += [x for x in json.load(open(lst))["inputs"] if x.endswith(".json") and x not in s]
    return s + [x for x in V4_EXTRA if x not in s]


def macro_check(paper_dir, final):
    errors = []
    nt = os.path.join(paper_dir, "numbers.tex")
    defined = set(re.findall(r"\\defNUM\{([^}]+)\}", open(nt).read())) if os.path.exists(nt) else set()
    files = [os.path.join(paper_dir, "main.tex")] + sorted(glob.glob(os.path.join(paper_dir, "sections", "*.tex"))) \
        + sorted(glob.glob(os.path.join(paper_dir, "tables_v4", "*.tex")))
    pend = os.path.join(paper_dir, "pending.tex")
    if final:
        if os.path.exists(pend):
            errors.append("paper/v4/pending.tex still exists")
        if "pending.tex" in open(files[0]).read():
            errors.append("main.tex still includes pending.tex")
    for f in files:
        txt = V.strip_comments(open(f, encoding="utf-8").read())
        for k in [k for k in re.findall(r"\\(?:nm|pv)\{([^}]+)\}", txt) if "#" not in k]:
            if k not in defined:
                errors.append(f"{os.path.relpath(f, ROOT)}: macro {k} not defined in numbers.tex")
    for f in sorted(glob.glob(os.path.join(paper_dir, "tables_v4", "*.tex"))):
        txt = V.strip_comments(open(f, encoding="utf-8").read())
        for idx, line in enumerate(txt.splitlines(), 1):
            if "\u2014" in line or "---" in line:
                errors.append(f"{os.path.relpath(f, ROOT)}:{idx}: em-dash")
            if re.search(r"\b\d+\.\d+\b", re.sub(r"\d*\.?\d+\\(?:line|text|column)width", "", line)):
                errors.append(f"{os.path.relpath(f, ROOT)}:{idx}: literal decimal in hand table (use a macro)")
    return errors


def run(paper_dir, final):
    errors, notes, n = V.check(paper_dir, ROOT, summaries(), final=final)
    errors = [e.replace("paper/v3/", "paper/v4/") for e in errors]
    errors += macro_check(paper_dir, final)
    return V.report(errors, notes, n)


def selftest():
    with tempfile.TemporaryDirectory() as td:
        pd = os.path.join(td, "sections")
        os.makedirs(pd)
        os.makedirs(os.path.join(td, "tables_v4"))
        open(os.path.join(td, "main.tex"), "w").write("\\input{pending.tex}\n")
        open(os.path.join(td, "pending.tex"), "w").write("")
        open(os.path.join(td, "numbers.tex"), "w").write("\\defNUM{a}{1}\n")
        open(os.path.join(pd, "x.tex"), "w").write("\\nm{a} and \\nm{b}\n")
        open(os.path.join(td, "tables_v4", "t.tex"), "w").write("x & 0.5 \\\\\n")
        e = macro_check(td, final=True)
        assert any("macro b" in x for x in e) and not any("macro a " in x for x in e), e
        assert any("pending.tex still exists" in x for x in e) and any("includes pending" in x for x in e), e
        assert any("literal decimal" in x for x in e), e
    V.selftest()
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    sys.exit(selftest() if "--selftest" in argv else run(PAPER_DIR, "--final" in argv))
