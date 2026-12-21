"""MedMentions download and BIO conversion.

The conversion functions (irakurri_pubtator, bio_etiketatu, esaldika,
kargatu_medmentions) are copied unchanged from the assignment brief, so their
Basque names are kept. Everything else here is ours.

Sentence format (same as the course lab):
    {"pmid": "25763772", "tokens": [...], "labels": ["B-T116", "O", ...]}
Labels are UMLS semantic type ids; labels.py maps them to MED / groups.
"""
from __future__ import annotations

import gzip
import re
from pathlib import Path
from typing import Dict, List, Tuple

URL = "https://github.com/chanzuckerberg/MedMentions/raw/master/full/data"
FILES = {
    "corpus": "corpus_pubtator.txt.gz",
    "train": "corpus_pubtator_pmids_trng.txt",
    "dev": "corpus_pubtator_pmids_dev.txt",
    "test": "corpus_pubtator_pmids_test.txt",
}

# --------------------------------------------------------------------------
# Given by the brief (do not change: the report describes these decisions)
# --------------------------------------------------------------------------
TOKEN_RE = re.compile(r"\w+|[^\w\s]")
AMAIERAK = {".", "?", "!"}


def irakurri_pubtator(bidea: str) -> Dict[str, dict]:
    """PubTator fitxategia irakurtzen du.

    Irteera: {pmid: {"testua": str, "izenburu_luzera": int,
                      "aipamenak": [(hasiera, amaiera, mota), ...]}}
    Offsetak izenburua + " " + laburpena kateaketaren gainean daude.
    Mota anitzeko aipamenetan lehenengo mota gordetzen da.
    """
    dokumentuak = {}
    with gzip.open(bidea, "rt", encoding="utf-8") as f:
        for lerroa in f:
            lerroa = lerroa.rstrip("\n")
            if not lerroa:
                continue
            zatiak = lerroa.split("\t")
            if len(zatiak) == 6:  # aipamen-lerroa
                pmid, hasi, buka, _, motak, _ = zatiak
                dokumentuak[pmid]["aipamenak"].append((int(hasi), int(buka), motak.split(",")[0]))
            else:  # izenburua (|t|) edo laburpena (|a|)
                pmid, mota, testua = lerroa.split("|", 2)
                d = dokumentuak.setdefault(pmid, {"testua": "", "izenburu_luzera": 0, "aipamenak": []})
                if mota == "t":
                    d["testua"] = testua
                    d["izenburu_luzera"] = len(testua)
                else:
                    d["testua"] += " " + testua
    return dokumentuak


def bio_etiketatu(testua: str, aipamenak: List[Tuple[int, int, str]]):
    """Testua tokenizatu eta token bakoitzari BIO etiketa esleitzen dio.

    Token baten mugak aipamenaren barruan badaude, aipamenekoa da.
    Beste aipamen batekin gainjartzen diren aipamenak baztertzen dira.
    """
    tokenak = [(m.group(), m.start(), m.end()) for m in TOKEN_RE.finditer(testua)]
    etiketak = ["O"] * len(tokenak)
    baztertuak = 0
    for hasi, buka, mota in sorted(aipamenak):
        barrukoak = [i for i, (_, s, e) in enumerate(tokenak) if s >= hasi and e <= buka]
        if not barrukoak or any(etiketak[i] != "O" for i in barrukoak):
            baztertuak += 1
            continue
        etiketak[barrukoak[0]] = "B-" + mota
        for i in barrukoak[1:]:
            etiketak[i] = "I-" + mota
    return tokenak, etiketak, baztertuak


def esaldika(pmid: str, dok: dict) -> Tuple[List[dict], int]:
    """Dokumentua esalditan zatitzen du ('.', '?', '!' ondoren eta izenburuaren
    amaieran), aipamen baten erdian inoiz moztu gabe."""
    tokenak, etiketak, baztertuak = bio_etiketatu(dok["testua"], dok["aipamenak"])
    esaldiak, hasiera = [], 0
    for i, (tok, _, buka) in enumerate(tokenak):
        azkena = i == len(tokenak) - 1
        muga = tok in AMAIERAK or buka == dok["izenburu_luzera"]
        if azkena or (muga and not etiketak[i + 1].startswith("I-")):
            esaldiak.append({
                "pmid": pmid,
                "tokens": [t for t, _, _ in tokenak[hasiera:i + 1]],
                "labels": etiketak[hasiera:i + 1],
            })
            hasiera = i + 1
    return esaldiak, baztertuak


def kargatu_medmentions(corpusa: str, pmid_fitxategiak: Dict[str, str]) -> Dict[str, List[dict]]:
    """Zati bakoitzeko esaldien zerrenda itzultzen du: {"train": [...], "dev": [...], "test": [...]}."""
    dokumentuak = irakurri_pubtator(corpusa)
    datuak = {}
    for zatia, fitxategia in pmid_fitxategiak.items():
        with open(fitxategia) as f:
            pmidak = [l.strip() for l in f if l.strip()]
        datuak[zatia], guztira = [], 0
        for pmid in pmidak:
            esaldiak, baztertuak = esaldika(pmid, dokumentuak[pmid])
            datuak[zatia].extend(esaldiak)
            guztira += baztertuak
        print(f"{zatia}: {len(pmidak)} laburpen, {len(datuak[zatia])} esaldi, {guztira} aipamen baztertuta")
    return datuak


# --------------------------------------------------------------------------
# Ours
# --------------------------------------------------------------------------
def download(data_dir: str | Path) -> dict[str, Path]:
    """Download the four MedMentions files into ``data_dir`` if missing.

    Returns {"corpus": path, "train": path, "dev": path, "test": path}.
    Skips files that already exist, so re-running a notebook is cheap.
    """
    import urllib.request
    import tempfile
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for key, filename in FILES.items():
        path = data_dir / filename
        if not path.exists():
            url = f"{URL}/{filename}"
            temp_path = tempfile.mktemp(dir=data_dir)
            print(f"Downloading {url} to {path}...")
            try:
                urllib.request.urlretrieve(url, temp_path)
                temp_path = Path(temp_path)
                temp_path.rename(path)
            except Exception:
                if Path(temp_path).exists():
                    Path(temp_path).unlink()
                raise
        paths[key] = path
    return paths


def load_splits(data_dir: str | Path) -> dict[str, list[dict]]:
    """Return {"train", "dev", "test"} sentence lists with the ORIGINAL type labels.

    First call: download + kargatu_medmentions, then cache the result as
    ``data_dir/medmentions_bio.json``. Later calls just read the cache.
    Sanity check against the brief's table (36,980 / 12,093 / 12,302 sentences).
    """
    import json
    data_dir = Path(data_dir)
    cache_path = data_dir / "medmentions_bio.json"
    if cache_path.exists():
        with open(cache_path) as f:
            splits = json.load(f)
    else:
        paths = download(data_dir)
        pmid_fitxategiak = {k: paths[k] for k in ("train", "dev", "test")}
        splits = kargatu_medmentions(paths["corpus"], pmid_fitxategiak)
        with open(cache_path, "w") as f:
            json.dump(splits, f, indent=2)
    assert len(splits["train"]) == 36980
    assert len(splits["dev"]) == 12093
    assert len(splits["test"]) == 12302
    return splits


def first_abstracts(sentences: list[dict], n: int) -> list[dict]:
    """Sentences belonging to the first ``n`` distinct PMIDs, in corpus order.

    Z3 rule: LLMs AND the encoder baseline are evaluated on the first 150
    test abstracts, so both must use this same function.
    """
    pmids = set()
    first = []
    for s in sentences:
        if s["pmid"] not in pmids:
            pmids.add(s["pmid"])
            if len(pmids) > n:
                break
        first.append(s)
    return first


def group_by_pmid(sentences: list[dict]) -> dict[str, list[dict]]:
    """Map pmid -> its sentences in order (for whole-abstract prompting)."""
    by_pmid = {}
    for s in sentences:
        by_pmid.setdefault(s["pmid"], []).append(s)
    return by_pmid


def corpus_stats(splits: dict[str, list[dict]]) -> "pandas.DataFrame":
    """Per split: abstracts, sentences, mentions, tokens, mean/max sentence length.

    Table for the Data section of the report.
    """
    import pandas as pd
    rows = []
    for split, sentences in splits.items():
        pmids = {s["pmid"] for s in sentences}
        mentions = sum(sum(1 for l in s["labels"] if l.startswith("B-")) for s in sentences)
        tokens = sum(len(s["tokens"]) for s in sentences)
        lens = [len(s["tokens"]) for s in sentences]
        rows.append({
            "split": split,
            "abstracts": len(pmids),
            "sentences": len(sentences),
            "mentions": mentions,
            "tokens": tokens,
            "mean_len": round(sum(lens) / len(lens), 1),
            "max_len": max(lens),
        })
    return pd.DataFrame(rows).set_index("split")
