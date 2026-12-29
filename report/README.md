# Report (ACL template)

The assignment asks for a 3 to 6 page report (references and appendices not
counted) written with the ACL template. These are the official ACL LaTeX style
files, copied unchanged from
[acl-org/acl-style-files](https://github.com/acl-org/acl-style-files)
at commit `d5adc82` (2026-06-29). The assignment PDF links the older
`acl2020-templates.zip` and also allows the GitHub version; this is that
GitHub version.

| File | What it is |
| --- | --- |
| `acl.sty` | The style. Do not edit it. |
| `acl_natbib.bst` | Bibliography style. Do not edit it. |
| `acl_latex.tex` | The report (pdfLaTeX). It loads `preamble.tex` and the files in `sections/`. |
| `references.bib` | Bibliography. |
| `figures/` | Figures, copied from the Drive folder `report/figures` that `06_results.ipynb` writes. |

## Using it

- In `\usepackage[review]{acl}`, use `final` for the submitted version (it shows
  the author names) or `preprint` for a non-anonymous version with page numbers.
- Build locally with `latexmk -pdf acl_latex.tex`, or upload this folder to
  Overleaf (the official Overleaf template is
  [here](https://www.overleaf.com/latex/templates/association-for-computational-linguistics-acl-conference/jvxskxpnznfj)).
- Formatting guidelines: <https://acl-org.github.io/ACLPUB/formatting.html>
