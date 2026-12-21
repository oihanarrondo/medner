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
report/      ACL LaTeX report
```

Notebooks only exchange data through files on Google Drive:

```
MyDrive/medner/
├── data/    medmentions_bio.json, SemGroups.txt
└── runs/<config name>/   config.yaml, environment.json, dev/test metrics,
                          predictions (.jsonl), llm_raw.jsonl
```

## How to run

Every notebook runs on a Colab T4 from top to bottom. Open it from GitHub
in Colab (File → Open notebook → GitHub). The repo is private: add a GitHub
token as the Colab secret `GITHUB_TOKEN` first.

| Order | Notebook | GPU | Approx. time | Needs |
|---|---|---|---|---|
| 1 | `00_data.ipynb` | no | TODO | n/a |
| 2 | `01_z1_encoders.ipynb` | T4 | TODO | 00 |
| 3 | `02_z2_granularity.ipynb` | T4 | TODO | 01 |
| 4 | `03_z3_prompting.ipynb` | T4 | TODO | 01 |
| 5 | `04_exp_hybrid.ipynb` | T4 | TODO | 01, 02, 03 |
| 6 | `05_exp_qlora.ipynb` | T4 | TODO | 03 |
| 7 | `06_results.ipynb` | no | minutes | all |

Each run is skipped if its results already exist, so a notebook can be
restarted after Colab disconnects.

## Reproducibility

- **Seeds:** TODO (default 42; extra seeds listed per experiment).
- **Test set:** used once per system. `evaluate.evaluate_test` refuses to overwrite existing test metrics.
- **LLM:** temperature 0, exact model id and revision in each run's `environment.json`, raw outputs in `llm_raw.jsonl`.
- **Versions:** TODO (fill from `environment.json`, see `06_results`).

| Library | Version |
|---|---|
| python | TODO |
| torch | TODO |
| transformers | TODO |
| datasets | TODO |
| seqeval | TODO |
| peft / bitsandbytes / trl | TODO |

## AI use statement

TODO: which tools were used and for what (code, writing, data generation).
