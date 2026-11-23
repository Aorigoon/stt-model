#!/usr/bin/env python3
"""Prepare a LibriSpeech subset (Phase 1, English).

Input : data/raw/train-clean-100.tar.gz (OpenSLR SLR12, CC-BY-4.0)
        May be a PARTIAL download: the script streams the tar in order and
        stops at TARGET_HOURS, so a ~1.2 GB prefix (~19 h) is enough for 10 h.
Output: data/processed/en/*.wav (16 kHz mono) + data/processed/en/manifest.jsonl

LibriSpeech FLACs are already 16 kHz mono, so this is decode + re-wrap.
Transcripts come from each chapter's *.trans.txt, which sorts after its
FLACs in the tar, so FLAC bytes are buffered per chapter until the
transcript member arrives.

Usage:
    python scripts/prep_librispeech.py [--hours 10] [--tar PATH] [--out DIR]
"""
import argparse
import io
import os
import tarfile

import soundfile as sf

import common

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def flush_chapter(buf, transcripts, out_dir, mf, total, n, target_secs):
    """Write all buffered FLACs of one chapter. Returns (total, n)."""
    for uid, raw in buf:
        if total >= target_secs:
            break
        txt = transcripts.get(uid)
        if not txt:
            continue
        try:
            data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        except Exception as e:
            print(f"  skip {uid}: {e}")
            continue
        out_path = os.path.join(out_dir, f"{uid}.wav")
        dur = common.write_wav_16k(out_path, data, sr)
        common.append_manifest(mf, out_path, txt, "en", dur)
        total += dur
        n += 1
    return total, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=10.0)
    ap.add_argument("--tar", default=os.path.join(PROJECT_ROOT, "data", "raw", "train-clean-100.tar.gz"))
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "data", "processed", "en"))
    ap.add_argument("--manifest", default=os.path.join(PROJECT_ROOT, "data", "processed", "en", "manifest.jsonl"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    target_secs = args.hours * 3600
    total, n = 0.0, 0
    buf = []  # (uid, flac bytes) of the current chapter
    buf_chapter = None

    with open(args.manifest, "w", encoding="utf-8") as mf:
        try:
            tf = tarfile.open(args.tar, "r|gz")  # streaming read
            for m in tf:
                if total >= target_secs:
                    break
                if m.name.endswith(".flac"):
                    chapter = os.path.dirname(m.name)
                    if buf_chapter is not None and chapter != buf_chapter:
                        print(f"  WARNING: chapter {buf_chapter} ended without .trans.txt; dropping {len(buf)} buffered utts")
                        buf = []
                    buf_chapter = chapter
                    uid = os.path.splitext(os.path.basename(m.name))[0]
                    buf.append((uid, tf.extractfile(m).read()))
                elif m.name.endswith(".trans.txt"):
                    transcripts = {}
                    for line in tf.extractfile(m).read().decode("utf-8").splitlines():
                        uid, _, txt = line.partition(" ")
                        transcripts[uid] = txt
                    total, n = flush_chapter(buf, transcripts, args.out, mf, total, n, target_secs)
                    buf = []
                    buf_chapter = None
                    if n % 500 < 50:
                        print(f"  {n} utts, {total/3600:.2f}h", flush=True)
        except (EOFError, tarfile.ReadError) as e:
            print(f"tar stream ended early ({type(e).__name__}); keeping {n} utts, {total/3600:.2f}h")

    print(f"DONE: {n} utterances, {total/3600:.2f}h -> {args.out}")


if __name__ == "__main__":
    main()
