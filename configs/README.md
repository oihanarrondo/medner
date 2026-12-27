# Configs

One YAML file per experiment. The file name and `name` match, and `name`
becomes the run folder on Drive (`runs/<name>/`). Never edit a config after
its run has produced results: copy it under a new name instead.

Naming: `<level>_<model-short>_<labelset>_<what-varies>[_s<seed>]`

| Notebook | Configs to create |
|---|---|
| 01_z1 | 2 models × 3 learning rates (2e-5, 3e-5, 5e-5), `label_set: med` |
| 02_z2 | best Z1 model × `group`, `type` (G1 is the Z1 run itself) |
| 03_z3 | encoder baseline `group6`; LLM k = 0/1/3/5 × random/similar |
| 04_hybrid | LLM typing on top of the best Z1 run: k = 0 / 5 similar × Z1 / oracle spans |
| 05_qlora | one QLoRA run (+ its evaluation) |

Same epochs and batch size for both Z1 models: the brief asks for the same
search budget. Extra seeds (`_s1`, `_s2`) only where two systems are < 1 F1 apart.
The extra seeds of G1, G2 and G3 have no YAML: `02_z2` derives them from the base
config, changing only name, seed and notes (saved in each run's `config.yaml`).

The examples below are templates: copy, rename, fill the TODOs.
