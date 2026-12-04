# Style file sources

Official ICLR 2026 template files, downloaded 2026-12-03 from the ICLR/Master-Template repository (branch master,
folder iclr2026/). They are used unmodified.

| File | URL | md5 |
|---|---|---|
| iclr2026_conference.sty | https://raw.githubusercontent.com/ICLR/Master-Template/master/iclr2026/iclr2026_conference.sty | a040392a6cfee8dc54aae17eb2635282 |
| iclr2026_conference.bst | https://raw.githubusercontent.com/ICLR/Master-Template/master/iclr2026/iclr2026_conference.bst | af983813ca1a1414954dbceae7baa2a1 |
| fancyhdr.sty | https://raw.githubusercontent.com/ICLR/Master-Template/master/iclr2026/fancyhdr.sty | e5d13d98d57bd53d4fed3aa61bd29c86 |
| math_commands.tex | https://raw.githubusercontent.com/ICLR/Master-Template/master/iclr2026/math_commands.tex | a71653715108dc62b66e3a0bde0307d8 |

natbib.sty comes from the tectonic bundle.

main.tex uses `\usepackage{iclr2026_conference,times}`, `\iclrfinalcopy` (no line ruler), and `\lhead{Preprint.}`
after `\maketitle`, which replaces the style's "Published as a conference paper at ICLR 2026" header.
`\PassOptionsToPackage{table}{xcolor}` precedes the style because its eso-pic dependency loads xcolor first.
The bibliography uses `\bibliographystyle{iclr2026_conference}` with references_v3.bib (51 entries).
