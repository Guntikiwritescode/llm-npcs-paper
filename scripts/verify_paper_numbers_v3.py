#!/usr/bin/env python3
"""Audits paper/v3 (main.tex, sections/*.tex, tables/*.tex, numbers.tex) for AI prose tells, credit leaks, local path
leaks and unbacked numbers. Started from the v2 checks of the earlier paper.

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/verify_paper_numbers_v3.py [--phase1] [--final] [--selftest]
  --phase1  report missing summary JSON files as notes instead of failures
  --final   also fail on any remaining \\todo{...}, [TBD] or \\NUMTODO placeholder, and on \\nocite{*}
  --selftest  run the checks on small synthetic files
"""
import glob
import json
import os
import re
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PAPER_DIR = os.path.join(ROOT, "paper", "v3")

BANNED_WORDS = [
    r"\bdelve[sd]?\b", r"\bdelving\b", r"\bunderscore[sd]?\b", r"\bunderscoring\b", r"\bpivotal\b",
    r"\brealm[s]?\b", r"\btapestr(?:y|ies)\b", r"\btestament\b", r"\bparadigm\s+shift\b", r"\bgroundbreaking\b",
    r"\bseamlessly\b", r"\bnotably\b", r"\bimportantly\b", r"\bit\s+is\s+worth\s+noting\b",
    r"\bco-authored-by\b", r"\bcrucial\b", r"\bparadigms?\b",
    r"\brobust(?:ly|ness)?\b", r"\bcomprehensive(?:ly)?\b", r"\bsophisticated\b", r"\bseamless\b",
    r"\bshowcas(?:e|es|ed|ing)\b", r"\bautonomous(?:ly)?\b", r"\bhype\b",
]
# Spaced en-dash used as a dash in prose (" -- "); unspaced number ranges such as 3--70 stay allowed.
SPACED_DASH = re.compile(r"\s--\s")
# "X, not Y" slogans: a comma, "not", then a short noun phrase ending the clause (heuristic).
SLOGAN = re.compile(r",\s+not\s+(?:a|an|the)?\s*\w+[.;]", re.I)

# v3 summaries plus the v1 summaries reused for continuity, as in the v2 mode.
V3_SUMMARIES = [
    "exp_epistemic/summary.json",
    "exp_agency/summary.json",
    "exp_agency/v3_b1/summary_v3_b1.json",
    "exp_epistemic/v3/summary_v3_epistemic.json",
    "exp_agency/v3_b2_b3/summary_v3_b2b3.json",
    "paper/v3/v3_facts.json",
    "exp_epistemic/v3/think_audit_v3.json",
    "exp_epistemic/v3/audit/scan_v3.json",
    "exp_agency/v3_b1/check_ctx_invariance.json",
    "paper/v3/v2_import_facts.json",
]
# The v3 paper also prints the v2 results; scripts/build_v3_numbers.py lists the v2 summary files it rebuilt them from.
_V2_LIST = os.path.join(ROOT, "paper", "v3", "v2_import_inputs.json")
if os.path.exists(_V2_LIST):
    V3_SUMMARIES += [x for x in json.load(open(_V2_LIST))["inputs"] if x.endswith(".json") and x not in V3_SUMMARIES]


def strip_comments(tex):
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def collect_json_numbers(obj, bag):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        bag.add(f"{obj}")
        bag.add(f"{abs(obj)}")
        if isinstance(obj, float):
            obj = abs(obj)
            for d in (1, 2, 3, 4):
                bag.add(f"{obj:.{d}f}")
                bag.add(f"{obj * 100:.{d}f}")
            bag.add(f"{round(obj)}")
            bag.add(f"{round(obj * 100)}")
    elif isinstance(obj, dict):
        for v in obj.values():
            collect_json_numbers(v, bag)
    elif isinstance(obj, list):
        for v in obj:
            collect_json_numbers(v, bag)


def check(paper_dir, root, summaries, phase1=False, final=False):
    errors, notes = [], []
    main_tex = os.path.join(paper_dir, "main.tex")
    numbers_tex = os.path.join(paper_dir, "numbers.tex")
    sums = [os.path.join(root, x) for x in summaries]
    for sp in sums:
        if os.path.exists(sp) and "/Users/" in open(sp, encoding="utf-8").read():
            errors.append(f"local /Users/ path leak in {os.path.relpath(sp, root)}")
    if not os.path.exists(main_tex):
        return [f"missing {os.path.relpath(main_tex, root)}"], notes, 0

    section_files = sorted(glob.glob(os.path.join(paper_dir, "sections", "*.tex")))
    table_files = sorted(glob.glob(os.path.join(paper_dir, "tables", "*.tex")))
    tex_files = [main_tex] + section_files + table_files
    for tf in tex_files + ([numbers_tex] if os.path.exists(numbers_tex) else []):
        if "/Users/" in open(tf, encoding="utf-8").read():
            errors.append(f"local /Users/ path leak in {os.path.relpath(tf, root)}")
    for tf in tex_files:
        clean = strip_comments(open(tf, encoding="utf-8").read())
        rel = os.path.relpath(tf, root)
        for idx, line in enumerate(clean.splitlines(), 1):
            if "\u2014" in line or "---" in line:
                errors.append(f"{rel}:{idx}: em-dash ('\u2014' or '---') found: {line.strip()[:90]}")
            for pat in BANNED_WORDS:
                if re.search(pat, line, flags=re.I):
                    errors.append(f"{rel}:{idx}: banned word/{pat}/: {line.strip()[:90]}")
            if "/tables/" not in tf and "tables" + os.sep not in tf and SPACED_DASH.search(line) \
                    and "&" not in line:
                errors.append(f"{rel}:{idx}: spaced en-dash used as a dash: {line.strip()[:90]}")
            if SLOGAN.search(line):
                notes.append(f"{rel}:{idx}: possible 'X, not Y' slogan, check by hand: {line.strip()[:90]}")
            if final and ("\\todo{" in line or "[TBD]" in line or "\\nocite{*}" in line):
                errors.append(f"{rel}:{idx}: placeholder left: {line.strip()[:90]}")

    allowed = set()
    for sp in sums:
        if os.path.exists(sp):
            collect_json_numbers(json.load(open(sp, encoding="utf-8")), allowed)
        elif phase1:
            notes.append(f"summary JSON not present yet: {os.path.relpath(sp, root)}")
        else:
            errors.append(f"Missing summary JSON: {os.path.relpath(sp, root)}")

    if os.path.exists(numbers_tex):
        nt = strip_comments(open(numbers_tex, encoding="utf-8").read())
        n_todo = len(re.findall(r"\\NUMTODO\{", nt))
        if n_todo:
            (errors if final else notes).append(f"paper/v3/numbers.tex: {n_todo} \\NUMTODO macro(s) (summaries missing)")
        for m in re.finditer(r"\b\d+\.\d+\b", nt):
            if m.group(0) not in allowed:
                errors.append(f"paper/v3/numbers.tex literal {m.group(0)} not found in summary JSON files")
    else:
        errors.append("missing paper/v3/numbers.tex (run scripts/build_v3_numbers.py)")

    for tf in [main_tex] + section_files:
        rel = os.path.relpath(tf, root)
        clean = strip_comments(open(tf, encoding="utf-8").read())
        for idx, line in enumerate(clean.splitlines(), 1):
            if any(c in line for c in ("\\textwidth", "\\linewidth", "\\columnwidth", "\\vspace", "\\hspace", "scale=")):
                continue
            for m in re.finditer(r"\b(\d+\.\d+)\s*\\%", line):
                if m.group(1) not in allowed:
                    errors.append(f"{rel}:{idx}: decimal percentage {m.group(1)}% not backed (use a numbers.tex macro): "
                                  f"{line.strip()[:90]}")
            for m in re.finditer(r"\$?\bp\$?\s*(?:<|=|\\le|\\leq)\s*\$?(\d*\.\d+(?:[eE]-?\d+)?)", line):
                if m.group(1) not in allowed:
                    errors.append(f"{rel}:{idx}: p-value {m.group(1)} not backed by summary JSON: {line.strip()[:90]}")

    for tf in table_files:
        rel = os.path.relpath(tf, root)
        clean = strip_comments(open(tf, encoding="utf-8").read())
        for idx, line in enumerate(clean.splitlines(), 1):
            for m in re.finditer(r"\b\d+\.\d+\b", line):
                if m.group(0) not in allowed:
                    errors.append(f"{rel}:{idx}: literal {m.group(0)} not found in summary JSON files")
    return errors, notes, len(tex_files)


def report(errors, notes, n):
    for x in notes:
        print("note:", x)
    if errors:
        print(f"VERIFY FAILED ({len(errors)} issue(s)):")
        for e in errors[:50]:
            print(" -", e)
        return 1
    print(f"VERIFY OK: {n} file(s) scanned; 0 prose/dash violations; all checked numbers backed by summary JSON.")
    return 0


def selftest():
    with tempfile.TemporaryDirectory() as td:
        pd = os.path.join(td, "paper", "v3")
        os.makedirs(os.path.join(pd, "sections"))
        json.dump({"x": 0.4321}, open(os.path.join(td, "s.json"), "w"))
        open(os.path.join(pd, "main.tex"), "w").write("\\input{sections/a}\n")
        open(os.path.join(pd, "numbers.tex"), "w").write("\\defNUM{a}{0.43}\n\\defNUM{b}{\\NUMTODO{b}}\n")
        open(os.path.join(pd, "sections", "a.tex"), "w").write("Fine text, p = 0.43.\n% notably ignored in comments\n")
        e, n, _ = check(pd, td, ["s.json"])
        assert not e, e
        e, n, _ = check(pd, td, ["s.json"], final=True)
        assert any("NUMTODO" in x for x in e), e
        open(os.path.join(pd, "sections", "a.tex"), "w").write("This is notably bad --- and p = 0.12.\n")
        e, n, _ = check(pd, td, ["s.json"])
        assert any("em-dash" in x for x in e) and any("banned" in x for x in e) and any("p-value" in x for x in e), e
        e, n, _ = check(pd, td, ["s.json", "missing.json"], phase1=True)
        assert any("not present" in x for x in n)
    print("SELFTEST OK")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--selftest" in argv:
        return selftest()
    errors, notes, n = check(PAPER_DIR, ROOT, V3_SUMMARIES, phase1="--phase1" in argv, final="--final" in argv)
    return report(errors, notes, n)


if __name__ == "__main__":
    sys.exit(main())
