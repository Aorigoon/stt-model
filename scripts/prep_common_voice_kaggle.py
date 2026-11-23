#!/usr/bin/env python3
"""Prepare a Common Voice subset from a Kaggle mirror (ar / zh-CN).

Kaggle mirrors used in Phase 1 keep the original Common Voice layout:
    <lang>/clips/*.mp3  +  <lang>/validated.tsv  (client_id, path, sentence, ...)

Input : data/raw/<name>/<lang>/  (unzipped Kaggle dataset)
Output: data/processed/<lang>/*.wav (16 kHz mono) + manifest.jsonl

MP3s are decoded with the ffmpeg CLI (48 kHz mono -> 16 kHz mono).
Rows are taken in validated.tsv order until TARGET_HOURS is reached.

Usage:
    python scripts/prep_common_voice_kaggle.py --src data/raw/ar-cv/ar \
        --lang ar --hours 10
    python scripts/prep_common_voice_kaggle.py --src data/raw/zh-cv/zh-CN \
        --lang zh --hours 10
"""
import argparse
import csv
import os
import sys

import common

csv.field_size_limit(sys.maxsize)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir containing clips/ and validated.tsv")
    ap.add_argument("--lang", required=True, choices=["ar", "zh", "es", "en"])
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--tsv", default="validated.tsv")
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "data", "processed", args.lang)
    manifest = os.path.join(out_dir, "manifest.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    tsv_path = os.path.join(args.src, args.tsv)
    clips_dir = os.path.join(args.src, "clips")
    target_secs = args.hours * 3600
    total, n, skipped = 0.0, 0, 0

    with open(tsv_path, encoding="utf-8") as f, \
            open(manifest, "w", encoding="utf-8") as mf:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if total >= target_secs:
                break
            src = os.path.join(clips_dir, row["path"])
            if not os.path.exists(src):
                skipped += 1
                continue
            uid = os.path.splitext(row["path"])[0]
            out_path = os.path.join(out_dir, f"{uid}.wav")
            try:
                dur = common.ffmpeg_mp3_to_wav16k(src, out_path)
            except Exception as e:  # corrupt clip: skip, keep going
                print(f"  skip {row['path']}: {e}")
                skipped += 1
                continue
            common.append_manifest(mf, out_path, row["sentence"], args.lang, dur)
            total += dur
            n += 1
            if n % 500 == 0:
                print(f"  {n} utts, {total/3600:.2f}h", flush=True)

    print(f"DONE: {n} utterances, {total/3600:.2f}h, skipped {skipped} -> {out_dir}")


if __name__ == "__main__":
    main()
