# MedNER 26-27: medical named entity recognition on MedMentions

Supervised NER on the full MedMentions corpus (PubTator, official
train/dev/test split), evaluated with strict span-level seqeval P/R/F1.

- **Z1** general vs biomedical encoder, single `MED` class
- **Z2** granularity: MED / UMLS semantic groups / 127 semantic types
- **Z3** instruction-tuned LLM with zero- and few-shot prompting
- **Explorations** hybrid system (encoder spans + LLM typing) and QLoRA fine-tuning of the LLM

## Layout

```
configs/     one YAML per experiment (see configs/README.md)
medner/      shared code imported by every notebook
notebooks/   one notebook per level, run in order
tests/       pytest tests for the pure functions (run locally, no GPU)
scripts/     export_requirements.py: uv.lock -> requirements.txt
report/      ACL LaTeX report
pyproject.toml, uv.lock   dependencies (source of truth)
requirements.txt          GENERATED; what Colab installs
```

Notebooks only exchange data through files on Google Drive:

```
MyDrive/medner/
├── data/    medmentions_bio.json, SemGroups.txt
└── runs/<config name>/   config.yaml, environment.json, dev/test metrics,
                          predictions (.jsonl), llm_raw.jsonl
```

## Local development (uv)

```bash
uv sync                    # creates .venv with Python from .python-version + all deps
uv run pytest              # tests for medner/ (CPU only)
uv run jupyter lab         # optional: open notebooks locally
uv add <package>           # add a dependency, then:
uv run scripts/export_requirements.py   # regenerate requirements.txt, commit both
```

`pyproject.toml` pins torch and numpy to the versions Colab ships, so the
lock only picks library versions that work with Colab's environment.
Colab installs only the direct dependencies from `requirements.txt` and
keeps its own torch/numpy/pandas/matplotlib.

## How to run

Every notebook runs on a Colab T4 from top to bottom. Click its badge to open
the version on `main` in Colab. The repo is private, so two things are needed once:

1. **To open the notebooks:** in Colab, File → Open notebook → GitHub, tick
   *Include private repos* and authorize access to GitHub.
2. **To run them:** add a GitHub token as the Colab secret `GITHUB_TOKEN`
   (the setup cell uses it to clone the repo).

Colab opens a copy: to keep edits, use File → Save a copy in GitHub.

| Order | Notebook | Open | GPU | Approx. time | Needs |
|---|---|---|---|---|---|
| 1 | `00_data.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oihan-ehu/medner/blob/main/notebooks/00_data.ipynb) | no | 10min | n/a |
| 2 | `01_z1_encoders.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oihan-ehu/medner/blob/main/notebooks/01_z1_encoders.ipynb) | T4 | 2h | 00 |
| 3 | `02_z2_granularity.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oihan-ehu/medner/blob/main/notebooks/02_z2_granularity.ipynb) | T4 | 4h 15min | 01 |
| 4 | `03_z3_prompting.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oihan-ehu/medner/blob/main/notebooks/03_z3_prompting.ipynb) | T4 | 14h | 01, 02 |
| 5 | `04_exp_hybrid.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oihan-ehu/medner/blob/main/notebooks/04_exp_hybrid.ipynb) | T4 | 30min | 01, 02, 03 |
| 6 | `05_exp_qlora.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oihan-ehu/medner/blob/main/notebooks/05_exp_qlora.ipynb) | T4 | 1h 30min | 03 |
| 7 | `06_results.ipynb` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oihan-ehu/medner/blob/main/notebooks/06_results.ipynb) | no | 5 min | all |

Each run is skipped if its results already exist, so a notebook can be
restarted after Colab disconnects.

## Reproducibility

- **Seeds:** 42 by default. Z2 (G1, G2, G3) also uses seeds 1 and 2 (`_s1`, `_s2` runs) and reports mean ± sample std.
- **Test set:** used once per system. `evaluate.evaluate_test` refuses to overwrite existing test metrics.
- **LLM:** temperature 0, exact model id and revision in each run's `environment.json`, raw outputs in `llm_raw.jsonl`.
- **Versions:**

| Library | Version |
|---|---|
| python | 3.13.18 |
| torch | 2.14.1+cpu, 2.14.1+cu130 |
| transformers | 5.27.1 |
| datasets | 5.2.0 |
| seqeval | 1.2.2 |
| peft | 0.22.0 |
| bitsandbytes | 0.51.0 |
| trl | 1.20.0 |
| gpu_name | NVIDIA L4, Tesla T4 |
| model_revision | aa8e72537993ba99e69dfaafa59ed015b17504d1 |

## AI use statement

(See `ADIMEN_ARTIFIZIALA.md`)
