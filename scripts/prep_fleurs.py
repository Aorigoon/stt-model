#!/usr/bin/env python3
"""Prepare a Google FLEURS subset from an HF parquet shard (Phase 1, Urdu).

FLEURS (google/fleurs, CC-BY-4.0) is human-verified read speech — used here
as the VALIDATED Urdu source for the Hindustani (hi) pool, replacing the
unvalidated Kaggle mirror as the trusted part of the hi manifest.

Only the TRAIN split is used for training. The validation split is reserved
as a future Urdu eval set — do NOT mix it in.

Input : data/raw/fleurs_ur_pk_train.parquet (downloaded with curl, ~1.6 GB)
    https://huggingface.co/api/datasets/google/fleurs/parquet/ur_pk/train/0.parquet
Output: data/processed/hi/fleurs_*.wav (16 kHz mono) +
        data/processed/hi/manifest.validated.jsonl (FLEURS part only)

The merged hi manifest (FLEURS validated + filtered unvalidated mbilalcr07)
is built by scripts/merge_hi_manifest.py.

Audio in the parquet is 16 kHz mono WAV bytes; decoded with soundfile
(ffmpeg fallback). Transcripts are Urdu script; lang code stays "hi".

Usage:
    curl -L -o data/raw/fleurs_ur_pk_train.parquet \
      https://huggingface.co/api/datasets/google/fleurs/parquet/ur_pk/train/0.parquet
    python scripts/prep_fleurs.py [--hours 10] [--parquet PATH]
"""
import argparse
import io
import os

import pyarrow.parquet as pq
import soundfile as sf

import common

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=os.path.join(PROJECT_ROOT, "data", "raw", "fleurs_ur_pk_train.parquet"))
    ap.add_argument("--hours", type=float, default=10.0)
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "data", "processed", "hi")
    manifest = os.path.join(out_dir, "manifest.validated.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    target_secs = args.hours * 3600
    total, n, skipped = 0.0, 0, 0

    pf = pq.ParquetFile(args.parquet)
    print(f"rows: {pf.metadata.num_rows}, row_groups: {pf.metadata.num_row_groups}")
    # NOTE: read in small batches (iter_batches) — a whole row group of this
    # file is ~500 MB of audio bytes and read_row_group() OOM-killed this
    # script under the shared 6 GB cell limit (2026-11-13).
    with open(manifest, "w", encoding="utf-8") as mf:
        for batch in pf.iter_batches(batch_size=100,
                                     columns=["audio", "transcription", "id"]):
            if total >= target_secs:
                break
            audios = batch.column("audio").to_pylist()
            texts = batch.column("transcription").to_pylist()
            ids = batch.column("id").to_pylist()
            for aud, txt, fid in zip(audios, texts, ids):
                if total >= target_secs:
                    break
                if not txt or not txt.strip():
                    skipped += 1
                    continue
                # NB: FLEURS `id` is the *sentence* id, NOT unique per row —
                # the same sentence is read by up to 4 speakers. Use the
                # running row index for a unique filename (2026-11-13 fix:
                # id-based names collided and overwrote each other).
                uid = f"fleurs_ur_{n:05d}"
                out_path = os.path.join(out_dir, f"{uid}.wav")
                try:
                    data, sr = sf.read(io.BytesIO(aud["bytes"]), dtype="float32", always_2d=False)
                    dur = common.write_wav_16k(out_path, data, sr)
                except Exception:
                    try:  # fallback: ffmpeg decode of the raw bytes
                        dur = common.ffmpeg_bytes_to_wav16k(aud["bytes"], out_path)
                    except Exception as e:
                        skipped += 1
                        continue
                common.append_manifest(mf, out_path, txt, "hi", dur)
                total += dur
                n += 1
            print(f"  {n} utts, {total/3600:.2f}h", flush=True)
            del batch, audios, texts, ids

    print(f"DONE: {n} utterances, {total/3600:.2f}h, skipped {skipped} -> {manifest}")


if __name__ == "__main__":
    main()
