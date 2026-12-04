#!/usr/bin/env python3
"""The paper/v4 checks (scripts/verify_paper_numbers_v4.py) run on paper/v5, plus a style scan of the .tex sources
and of the full text of the compiled main.pdf (figure text included).

Usage: PYTHONDONTWRITEBYTECODE=1 python3 -B scripts/verify_paper_numbers_v5.py [--final] [--selftest]
Style scan: banned phrases (version labels, internal task codes, script file names), British spellings, hype words,
em-dashes, unresolved references ("??") and local paths. Bibliography lines and URLs are skipped in the PDF scan.
"""
import glob
import os
import re
import sys
import tempfile

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import verify_paper_numbers_v3 as V3  # noqa: E402
import verify_paper_numbers_v4 as V4  # noqa: E402

ROOT = V4.ROOT
PAPER_DIR = os.path.join(ROOT, "paper", "v5")
BANNED = [r"earlier sweep", r"this version", r"\bB2 v3\b", r"\bB3 v3\b", r"b2v3", r"b3v3", r"\bv[2-5]\b",
          r"\b\w+_v\d\.py\b", r"\bnovel\b", r"\bnotably\b", r"\bimportantly\b", r"\bcrucial\b", r"\bpivotal\b",
          r"\bdelve", r"\brealm\b", r"\btapestry", r"\btestament\b", r"\bgroundbreaking", r"\bshowcase", r"\bleverag", r"\bunderscore", r"\bseamless", r"\brobust", r"\bcomprehensive", r"\bparadigm", r"/Users/",
          r"\u2014"]
BRITISH = [r"\b\w*(?:favour|behaviour|colour|honour|labour|neighbour|rumour|armour)\w*\b",
           r"\b\w+(?:ised|ising|isation|ises)\b", r"\b(?:organise|recognise|summarise|anonymise|realise|analyse|"
           r"emphasise|minimise|maximise|randomise|prioritise|categorise|standardise|normalise|capitalise)\b",
           r"\bmanoeuvre\w*", r"\bcentre[sd]?\b", r"\bdefence\b", r"\boffence\b", r"\bgrey\b", r"\bmodelled\b",
           r"\blabelled\b", r"\btravelled\b", r"\bfavourite\b", r"\bwhilst\b", r"\bamongst\b"]
# words ending in -ise that are also American
OK_ISE = {"rise", "rises", "risen", "wise", "otherwise", "likewise", "noise", "noises", "poise", "praise", "praised",
          "praises", "promise", "promised", "promises", "premise", "premises", "precise", "concise", "exercise",
          "exercised", "exercises", "advertise", "advise", "advised", "advises", "devise", "devised", "revise",
          "revised", "revises", "supervise", "supervised", "surprise", "surprised", "surprises", "surprising",
          "enterprise", "expertise", "compromise", "compromised", "compromises", "comprise", "comprised", "comprises",
          "comprising", "disguise", "disguised", "franchise", "merchandise", "televise", "improvise", "improvised",
          "chastise", "despise", "excise", "incise", "arise", "arises", "arising", "raise", "raised", "raises",
          "raising", "cruise", "bruise", "guise", "paradise", "treatise", "demise", "rising", "promising",
          "advising", "devising", "revising", "exercising", "compromising", "uprising", "uprisings", "apprise",
          "precisely", "concisely", "wisely", "noisy", "practise"}
# proper nouns or quoted strings that keep their spelling
OK_WORDS = {"Centre", "Mos"}


LST = re.compile(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", re.S)


def listing_words(paper_dir):
    """British spellings that occur inside verbatim prompt listings; these are reproduced as sent and allowed."""
    words = set()
    for f in glob.glob(os.path.join(paper_dir, "sections", "*.tex")):
        for blk in LST.findall(open(f, encoding="utf-8").read()):
            for pat in BRITISH:
                words |= {m.group(0).lower() for m in re.finditer(pat, blk, flags=re.I)}
    return words


def style_hits(text, where, allow=frozenset()):
    out = []
    for idx, line in enumerate(text.splitlines(), 1):
        if "http" in line or "doi" in line.lower() or "arxiv" in line.lower():
            continue
        for pat in BANNED:
            m = re.search(pat, line, flags=re.I if pat[0] != "\\" or "v[2-5]" not in pat else 0)
            if m:
                out.append(f"{where}:{idx}: banned /{pat}/ '{m.group(0)}': {line.strip()[:90]}")
        for pat in BRITISH:
            for m in re.finditer(pat, line, flags=re.I):
                w = m.group(0)
                if w.lower() in OK_ISE or w in OK_WORDS or w.lower() in allow:
                    continue
                out.append(f"{where}:{idx}: British spelling '{w}': {line.strip()[:90]}")
        if "??" in line:
            out.append(f"{where}:{idx}: unresolved reference '??': {line.strip()[:90]}")
    return out


def tex_scan(paper_dir):
    """Every .tex file reached from main.tex through \\input (recursively); numbers.tex is scanned on its values."""
    seen, todo = [], ["main.tex"]
    while todo:
        u = todo.pop(0)
        p = os.path.join(paper_dir, u if u.endswith(".tex") else u + ".tex")
        if p in seen or not os.path.exists(p):
            continue
        seen.append(p)
        todo += re.findall(r"\\input\{([^}]+)\}", V3.strip_comments(open(p, encoding="utf-8").read()))
    errs = []
    for f in seen:
        txt = V3.strip_comments(open(f, encoding="utf-8").read())
        txt = re.sub(r"\\defNUM\{[^}]*\}", "", txt)
        txt = re.sub(r"\\(?:nm|pv|input|label|ref|eqref|cite[pt]?|includegraphics(?:\[[^]]*\])?|IfFileExists)"
                     r"\{[^}]*\}", "", txt)
        lst = LST.findall(txt)
        errs += style_hits(LST.sub("", txt), os.path.relpath(f, ROOT))
        errs += style_hits("\n".join(lst), os.path.relpath(f, ROOT) + " (listing)", allow=ALL_BRIT)
    return errs


class _All(frozenset):
    def __contains__(self, x):
        return True


ALL_BRIT = _All()


def pdf_scan(pdf, paper_dir=PAPER_DIR):
    if not os.path.exists(pdf):
        return [f"missing {os.path.relpath(pdf, ROOT)}"]
    import pypdf
    r = pypdf.PdfReader(pdf)
    errs = []
    in_refs = False
    in_prompts = False
    lw = listing_words(paper_dir)
    for i, p in enumerate(r.pages, 1):
        t = p.extract_text() or ""
        if re.search(r"^\s*REFERENCES\s*$", t, flags=re.M):
            in_refs = True
            t = t.split("REFERENCES")[0]
        elif in_refs and re.search(r"^\s*A\s+[A-Z][A-Z ]+$", t, flags=re.M):
            in_refs = False
            t = t[re.search(r"^\s*A\s+[A-Z][A-Z ]+$", t, flags=re.M).start():]
        elif in_refs:
            continue
        t = re.sub(r"-\n(?=[a-z])", "", t)
        if re.search(r"^\s*[A-Z]\s+P\s?ROMPTS\s*$", t, flags=re.M):
            in_prompts = True
        errs += style_hits(t, f"main.pdf p{i}", allow=lw if in_prompts else frozenset())
    return errs


def run(paper_dir, final):
    V4.PAPER_DIR = paper_dir
    V4.V4_EXTRA = [x.replace("paper/v4/", "paper/v5/") for x in V4.V4_EXTRA]
    V4.V4_EXTRA.append("exp_agency/v3_b2_b3/b2_extra_v4.json")
    errors, notes, n = V3.check(paper_dir, ROOT, V4.summaries(), final=final)
    errors = [e.replace("paper/v3/", "paper/v5/") for e in errors]
    errors += V4.macro_check(paper_dir, final)
    errors += tex_scan(paper_dir)
    if final:
        errors += pdf_scan(os.path.join(paper_dir, "main.pdf"), paper_dir)
    return V3.report(errors, notes, n)


def selftest():
    e = style_hits("We favoured this version of the B2 v3 run, analyse_v2.py and organised it.\nSee ??.", "x")
    assert any("this version" in x for x in e) and any("favoured" in x for x in e) and any("organised" in x for x in e)
    assert any("B2 v3" in x for x in e) and any("??" in x for x in e) and any("_v2.py" in x for x in e), e
    assert not style_hits("A promise to rise, otherwise precise; the Centre of Rome.", "y")
    with tempfile.TemporaryDirectory():
        pass
    V4.selftest()
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    sys.exit(selftest() if "--selftest" in argv else run(PAPER_DIR, "--final" in argv))
