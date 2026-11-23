#!/usr/bin/env python3
"""Top up a Common Voice manifest after audit dedupe drops.

The audit drops duplicate transcripts, which can pull a 10 h manifest
slightly under target. This script scans validated.tsv for rows whose clips
are NOT already in the manifest, converts them (ffmpeg MP3 -> 16 kHz WAV)
until the extra-hours target is met, and APPENDS the rows to the manifest.
Re-run the audit afterwards (it will dedupe any new duplicates).

Usage:
    python scripts/topup_cv.py --src data/raw/zh-cv/zh-CN --lang zh --hours 0.3
"""
import argparse
import csv
import json
import os
import sys

import common

csv.field_size_limit(sys.maxsize)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="dir containing clips/ and validated.tsv")
    ap.add_argument("--lang", required=True, choices=["ar", "zh", "es", "en"])
    ap.add_argument("--hours", type=float, default=0.3)
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "data", "processed", args.lang)
    manifest = os.path.join(out_dir, "manifest.jsonl")
    used = set()
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                used.add(os.path.splitext(os.path.basename(json.loads(line)["path"]))[0])
    print(f"{len(used)} clips already in manifest")

    tsv_path = os.path.join(args.src, "validated.tsv")
    clips_dir = os.path.join(args.src, "clips")
    target_secs = args.hours * 3600
    total, n, skipped = 0.0, 0, 0

    with open(tsv_path, encoding="utf-8") as f, \
            open(manifest, "a", encoding="utf-8") as mf:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if total >= target_secs:
                break
            uid = os.path.splitext(row["path"])[0]
            if uid in used:
                continue
            src = os.path.join(clips_dir, row["path"])
            if not os.path.exists(src):
                skipped += 1
                continue
            out_path = os.path.join(out_dir, f"{uid}.wav")
            try:
                dur = common.ffmpeg_mp3_to_wav16k(src, out_path)
            except Exception as e:
                skipped += 1
                continue
            common.append_manifest(mf, out_path, row["sentence"], args.lang, dur)
            used.add(uid)
            total += dur
            n += 1

    print(f"DONE: +{n} utterances, +{total/3600:.2f}h, skipped {skipped} -> {manifest}")


if __name__ == "__main__":
    main()
