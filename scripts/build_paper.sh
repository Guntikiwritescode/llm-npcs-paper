#!/usr/bin/env bash
# Rebuilds every number, table and figure of the paper from data/, compiles the PDF and checks each printed
# number against the summary files. Makes no model calls.
#
# Usage: scripts/build_paper.sh [work_dir]
#
# The builders expect the layout they were written in (data folders at the top level, the manuscript under
# paper/v5), so this script stages that layout in work_dir (a new temporary folder by default), with data/ linked
# and scripts/ and manuscript/ copied. The finished PDF is work_dir/paper/v5/main.pdf. The script then compares the
# rebuilt numbers.tex, tables and figures with the copies in manuscript/ and exits non-zero on any difference.
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${1:-$(mktemp -d)}"
mkdir -p "$WORK/paper/v2" "$WORK/paper/v3" "$WORK/paper/v4"
WORK="$(cd "$WORK" && pwd)"

for d in exp_agency exp_epistemic v2 v3 v2_pod_spend.jsonl; do
  ln -sfn "$REPO/data/$d" "$WORK/$d"
done
cp "$REPO/data/provenance/cache_provenance.json" "$WORK/paper/v2/"
cp "$REPO/data/provenance/v2_import_inputs.json" "$WORK/paper/v3/"
rm -rf "$WORK/scripts" "$WORK/paper/v5"
cp -R "$REPO/scripts" "$WORK/scripts"
cp -R "$REPO/manuscript" "$WORK/paper/v5"
rm -f "$WORK/paper/v5/paper.pdf" "$WORK/paper/v5/main.pdf"

export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$WORK/.mplcache"
cd "$WORK"
python3 -B scripts/build_v5_numbers.py
python3 -B scripts/make_v5_figures.py
(cd paper/v5 && tectonic -X compile main.tex)
python3 -B scripts/verify_paper_numbers_v5.py --final

status=0
for f in numbers.tex tables tables_v4; do
  if ! diff -rq "$REPO/manuscript/$f" "paper/v5/$f" >/dev/null; then
    echo "DIFFERS: manuscript/$f"; status=1
  fi
done
for f in "$REPO"/manuscript/figures/*.pdf; do
  b="$(basename "$f")"
  if ! cmp -s "$f" "paper/v5/figures/$b"; then echo "DIFFERS: manuscript/figures/$b"; status=1; fi
done
[ "$status" -eq 0 ] && echo "Rebuilt numbers, tables and figures match manuscript/. PDF: $WORK/paper/v5/main.pdf"
exit "$status"
