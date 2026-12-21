"""Shared code for the MedNER 26-27 project (MedMentions NER).

Modules, in the order the notebooks first need them:
    runs      configs, seeds, run folders, saving results
    data      download + BIO conversion (code given by the brief)
    labels    label sets: MED, semantic groups, semantic types
    encoder   fine-tuning token-classification encoders (Z1, Z2)
    evaluate  seqeval reports, test-once guard, error analysis
    llm       prompting, llm_to_bio, hybrid system, QLoRA (Z3 + explorations)

Rule of thumb: if two notebooks would contain the same code, it belongs here.
If it is a decision, a result or an interpretation, it belongs in a notebook.
"""
