#!/usr/bin/env python3
"""Prepare the Urdu (Hindustani) Common Voice subset from a Kaggle mirror.

Source: kaggle mbilalcr07/common-voice-urdu-dataset (Common Voice ur, CC0).
Layout: metadata.csv (file_name | transcription) + wavs/*.wav
Output: data/processed/hi/*.wav (16 kHz mono) + data/processed/hi/manifest.jsonl

NOTE: Hindi/Urdu audio is one spoken language ("Hindustani"); the manifest
uses lang code "hi" for the whole pool. Script handling is a later stage.

Usage:
    python scripts/prep_cv_urdu.py [--src data/raw/ur-cv] [--hours 10]
"""
import argparse
import csv
import os

import common

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(PROJECT_ROOT, "data", "raw", "ur-cv"))
    ap.add_argument("--hours", type=float, default=10.0)
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "data", "processed", "hi")
    manifest = os.path.join(out_dir, "manifest.jsonl")
    os.makedirs(out_dir, exist_ok=True)

    meta_path = os.path.join(args.src, "metadata.csv")
    wavs_dir = os.path.join(args.src, "wavs")
    target_secs = args.hours * 3600
    total, n, skipped = 0.0, 0, 0

    with open(meta_path, encoding="utf-8") as f, \
            open(manifest, "w", encoding="utf-8") as mf:
        reader = csv.reader(f, delimiter="|")
        for row in reader:
            if total >= target_secs:
                break
            if len(row) < 2:
                skipped += 1
                continue
            # metadata.csv rows: file_name | sha256 | transcription
            fname = row[0].strip()
            transcript = (row[2] if len(row) >= 3 else row[1]).strip()
            src = os.path.join(wavs_dir, fname)
            if not os.path.exists(src):
                skipped += 1
                continue
            try:
                data, sr = common.read_audio_any(src)
            except Exception as e:
                print(f"  skip {fname}: {e}")
                skipped += 1
                continue
            out_path = os.path.join(out_dir, os.path.splitext(fname)[0] + ".wav")
            dur = common.write_wav_16k(out_path, data, sr)
            common.append_manifest(mf, out_path, transcript, "hi", dur)
            total += dur
            n += 1
            if n % 500 == 0:
                print(f"  {n} utts, {total/3600:.2f}h", flush=True)

    print(f"DONE: {n} utterances, {total/3600:.2f}h, skipped {skipped} -> {out_dir}")


if __name__ == "__main__":
    main()
