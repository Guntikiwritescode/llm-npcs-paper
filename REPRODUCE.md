# Reproduce the paper

Tested on macOS with Python 3.11.7, matplotlib 3.11.2, pypdf 6.21.4 and tectonic 0.17.0. No GPU is needed.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PATH="$PWD/.venv/bin:$PATH" scripts/build_paper.sh /tmp/paper-build
```

The script copies `scripts/` and `manuscript/` into the build folder and links `data/`. Without a folder argument it makes a temporary one. It builds `numbers.tex` and the tables, draws the figures, compiles `main.tex` and runs `verify_paper_numbers_v5.py --final`, which checks every number in the text and the PDF against the data. Last, it compares the rebuilt files with `manuscript/` and fails if anything differs. The PDF ends up at `/tmp/paper-build/paper/v5/main.pdf`.

## Scripts

The paper went through four drafts and the build scripts are named after them. Each one imports the one before and adds its own numbers. `build_v2_numbers.py` has the main RQ1, RQ2 and RQ3 results. `build_v3_numbers.py` adds the persona controls and the reasoning audit. `build_v4_numbers.py` adds the live game runs, the menu replay and the 272 BC probe, and `build_v5_numbers.py` adds the full probe count. The figure and check scripts work the same way. They expect the folder layout they were written in, so `build_paper.sh` sets that layout up in the build folder.

## Not included

The scripts that collected the data ran against Ollama servers on rented GPUs and are left out. The agent code is in [llms-as-game-npcs](https://github.com/Guntikiwritescode/llms-as-game-npcs). The live game numbers come from `data/exp_agency/extracted_existing.json`, which was counted from that repo's recorded runs. GPU server addresses in some error messages are blanked out.
