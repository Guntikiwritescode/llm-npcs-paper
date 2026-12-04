# Rules Over Biographies: Grounding Language-Model Strategy Agents in Character, Time, and Episodic Play

Abhinav Guntaka · December 2026

[Paper](manuscript/paper.pdf) · [Reproduction](REPRODUCE.md) · [Data](data/README.md)

Paper, data and analysis code for experiments on LLM agents that play historical rulers in *Total War: Rome II*. The experiments look at where a ruler's traits should go in the prompt, whether the 272 BC knowledge cutoff holds, and whether a record of earlier battles helps in later ones. The agents themselves are in [llms-as-game-npcs](https://github.com/Guntikiwritescode/llms-as-game-npcs).

## Quick start

Rebuilding the paper needs Python 3.11 and [tectonic](https://tectonic-typesetting.github.io):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PATH="$PWD/.venv/bin:$PATH" scripts/build_paper.sh
```

This rebuilds the numbers, tables, figures and PDF from `data/` and checks every number in the paper against the data. It takes under a minute and makes no model calls. [REPRODUCE.md](REPRODUCE.md) has the details.

## Repository structure

| Path | Contents |
|---|---|
| [manuscript/](manuscript/) | Paper PDF, LaTeX source, tables and figures |
| [data/](data/) | Model outputs and summaries the paper is built from |
| [scripts/](scripts/) | Build scripts and number checks |

## License and citation

The code is licensed under [GNU GPL version 3](LICENSE). The ICLR 2026 style files in `manuscript/` come from the ICLR Master-Template repository, see [STYLE_SOURCES.md](manuscript/STYLE_SOURCES.md). The manuscript and data have no separate reuse license.

To cite this work, use [CITATION.cff](CITATION.cff).
