#!/usr/bin/env python3
"""Package the v0 training bundle for Kaggle.

Reads the FINAL per-language manifests from data/processed/<lang>/,
builds a stratified train/val split, rewrites audio paths to their
Kaggle locations, builds the vocab, and stages everything under
kaggle_upload/ for `kaggle datasets create`.

Layout of kaggle_upload/ (= Kaggle dataset `zainislamicstudio/stt-v0`):
    data/processed/<lang>/*.wav     (hardlinks to local processed audio)
    data/train.jsonl                (Kaggle paths)
    data/val.jsonl                  (Kaggle paths)
    data/per_lang/<lang>.jsonl      (Kaggle paths, reference)
    vocab.json
    src/  scripts/  configs/        (code, real copies)
    README.md  TRAINING_PLAN.md  DATA_MANIFEST.md
    dataset-metadata.json

Usage:
    python scripts/package_kaggle.py [--staging kaggle_upload]

Requires the data-quality audit to be done first (manifests final).
"""
import argparse
import json
import os
import random
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import read_manifest  # noqa: E402
from src.tokenizer import build_vocab  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]
LANGS = ["en", "zh", "hi", "es", "ar"]
DATASET_ID = "zainislamicstudio/stt-v0"
KAGGLE_ROOT = "/kaggle/input/stt-v0"
VAL_FRACTION = 0.02
SEED = 42
MAX_VOCAB = 4096


def kaggle_path(local_path: str) -> str:
    """Map a local processed-audio path to its Kaggle dataset path."""
    p = Path(local_path)
    # .../data/processed/<lang>/<file> -> /kaggle/input/stt-v0/data/processed/<lang>/<file>
    parts = p.parts
    i = parts.index("processed")
    rel = Path("data") / "processed" / Path(*parts[i + 1:])
    return f"{KAGGLE_ROOT}/{rel.as_posix()}"


def main():
    ap = argparse.ArgumentParser(description="Package v0 bundle for Kaggle")
    ap.add_argument("--staging", default="kaggle_upload",
                    help="staging dir (relative to project root)")
    args = ap.parse_args()

    staging = (PROJECT / args.staging).resolve()
    if staging.exists():
        print(f"[package] removing existing staging dir {staging}")
        shutil.rmtree(staging)
    (staging / "data" / "processed").mkdir(parents=True)
    (staging / "data" / "per_lang").mkdir(parents=True)

    rng = random.Random(SEED)
    train_rows, val_rows = [], []
    total_hours = 0.0
    print("[package] manifests:")
    for lang in LANGS:
        manifest = PROJECT / "data" / "processed" / lang / "manifest.jsonl"
        rows = read_manifest(manifest)
        hours = sum(r["duration"] for r in rows) / 3600
        total_hours += hours
        # Stratified split per language.
        idx = list(range(len(rows)))
        rng.shuffle(idx)
        n_val = max(1, int(len(rows) * VAL_FRACTION))
        val_idx = set(idx[:n_val])
        lang_train = [r for i, r in enumerate(rows) if i not in val_idx]
        lang_val = [r for i, r in enumerate(rows) if i in val_idx]
        train_rows.extend(lang_train)
        val_rows.extend(lang_val)
        print(f"  {lang}: {len(rows)} utts, {hours:.2f} h "
              f"-> {len(lang_train)} train / {len(lang_val)} val")
        # Per-language manifest with Kaggle paths (reference).
        with open(staging / "data" / "per_lang" / f"{lang}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                r2 = dict(r, path=kaggle_path(r["path"]))
                fh.write(json.dumps(r2, ensure_ascii=False) + "\n")

    # Shuffle combined splits (train.py shuffles again per epoch, but a
    # language-interleaved file is nicer for inspection).
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    for name, rows in (("train", train_rows), ("val", val_rows)):
        with open(staging / "data" / f"{name}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                r2 = dict(r, path=kaggle_path(r["path"]))
                fh.write(json.dumps(r2, ensure_ascii=False) + "\n")
    train_hours = sum(r["duration"] for r in train_rows) / 3600
    val_hours = sum(r["duration"] for r in val_rows) / 3600
    print(f"[package] combined: {len(train_rows)} train ({train_hours:.2f} h), "
          f"{len(val_rows)} val ({val_hours:.2f} h), total {total_hours:.2f} h")

    # Vocab from TRAIN transcripts only.
    tok = build_vocab([r["transcript"] for r in train_rows], max_vocab=MAX_VOCAB)
    tok.save(staging / "vocab.json")
    print(f"[package] vocab: {tok.vocab_size} tokens -> vocab.json")

    # Code + configs + docs (real copies).
    for d in ("src", "scripts", "configs"):
        shutil.copytree(PROJECT / d, staging / d,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in ("README.md", "TRAINING_PLAN.md", "DATA_MANIFEST.md", "SMOKE_TEST.md"):
        src = PROJECT / f
        if src.exists():
            shutil.copy2(src, staging / f)
    print("[package] copied src/ scripts/ configs/ docs")

    # Audio: hardlinks (same filesystem, saves ~5 GB + copy time).
    # Only files referenced by the FINAL manifests (audit-dropped rows'
    # WAVs stay behind on disk and are NOT shipped).
    referenced = set()
    for lang in LANGS:
        for r in read_manifest(PROJECT / "data" / "processed" / lang / "manifest.jsonl"):
            referenced.add(Path(r["path"]).name)
    n_linked = 0
    for lang in LANGS:
        src_dir = PROJECT / "data" / "processed" / lang
        dst_dir = staging / "data" / "processed" / lang
        dst_dir.mkdir(parents=True, exist_ok=True)
        for wav in sorted(src_dir.glob("*.wav")):
            if wav.name not in referenced:
                continue
            os.link(wav, dst_dir / wav.name)
            n_linked += 1
    print(f"[package] hardlinked {n_linked} wav files "
          f"(manifest-referenced only)")

    # Dataset metadata. Kaggle allows exactly ONE license per dataset:
    # CC-BY-4.0 is the most restrictive of our data licenses (LibriSpeech,
    # MLS, FLEURS are CC-BY-4.0; Common Voice is CC0, which may be
    # redistributed with attribution). Per-dataset licenses are documented
    # in DATA_MANIFEST.md.
    meta = {
        "title": "STT v0 - streaming multilingual transducer",
        "id": DATASET_ID,
        "licenses": [{"name": "CC-BY-4.0"}],
    }
    with open(staging / "dataset-metadata.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print(f"[package] wrote dataset-metadata.json (id {DATASET_ID})")

    total_bytes = sum(p.stat().st_size for p in staging.rglob("*") if p.is_file())
    print(f"[package] staging dir: {staging}")
    print(f"[package] total size: {total_bytes / 1e9:.2f} GB "
          f"(wav hardlinks share blocks with data/processed)")
    print("[package] next: cd kaggle_upload && "
          "kaggle datasets create -p .  (or: kaggle datasets version -p . -m 'v2')")


if __name__ == "__main__":
    main()
