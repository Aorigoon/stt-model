#!/usr/bin/env python3
"""Prepare a Multilingual LibriSpeech (MLS) Spanish subset from HF parquet.

MLS Spanish (OpenSLR SLR94, CC-BY-4.0) is 50 GB as FLAC, so Phase 1 takes
only the first HF parquet shard(s) of the train split:
    https://huggingface.co/api/datasets/facebook/multilingual_librispeech/parquet/spanish/train/<N>.parquet
Each shard is ~486 MB (~25-30 h). Audio is stored as OPUS bytes in the
`bytes` column (transcript in `transcript`, id in `id`); decoded with ffmpeg.

Input : data/raw/mls_spanish_train_<N>.parquet (downloaded with curl)
Output: data/processed/es/*.wav (16 kHz mono) + data/processed/es/manifest.jsonl

Usage:
    curl -L -o data/raw/mls_spanish_train_0.parquet \
      https://huggingface.co/api/datasets/facebook/multilingual_librispeech/parquet/spanish/train/0.parquet
    python scripts/prep_mls_spanish.py --hours 10
"""
import argparse
import os

import pyarrow.parquet as pq

import common

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", default=[os.path.join(PROJECT_ROOT, "data", "raw", "mls_spanish_train_0.parquet")])
    ap.add_argument("--hours", type=float, default=10.0)
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "data", "processed", "es")
    manifest = os.path.join(out_dir, "manifest.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    target_secs = args.hours * 3600
    total, n, skipped = 0.0, 0, 0

    with open(manifest, "w", encoding="utf-8") as mf:
        for shard in args.shards:
            if total >= target_secs:
                break
            print(f"reading {shard} ...")
            pf = pq.ParquetFile(shard)
            for rg_idx in range(pf.metadata.num_row_groups):
                if total >= target_secs:
                    break
                batch = pf.read_row_group(rg_idx, columns=["audio", "transcript", "id"])
                audios = batch.column("audio").to_pylist()
                texts = batch.column("transcript").to_pylist()
                ids = batch.column("id").to_pylist()
                for aud, txt, uid in zip(audios, texts, ids):
                    if total >= target_secs:
                        break
                    out_path = os.path.join(out_dir, f"{uid}.wav")
                    try:
                        dur = common.ffmpeg_bytes_to_wav16k(aud["bytes"], out_path)
                    except Exception as e:
                        skipped += 1
                        continue
                    common.append_manifest(mf, out_path, txt, "es", dur)
                    total += dur
                    n += 1
                print(f"  rg {rg_idx}: {n} utts, {total/3600:.2f}h", flush=True)

    print(f"DONE: {n} utterances, {total/3600:.2f}h, skipped {skipped} -> {out_dir}")


if __name__ == "__main__":
    main()
