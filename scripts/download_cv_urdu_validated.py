#!/usr/bin/env python3
"""Download ONLY the validated Common Voice Urdu clips needed for Phase 1.

Source: Kaggle cookiefinder/mozilla-common-voice-urdu (full CV ur release,
6.38 GB) — but instead of the whole zip, this downloads validated.tsv once
and then only the first N clip files listed in it (target ~10 h of audio),
using the Kaggle API with a small thread pool. Saves ~6 GB of download.

Why this mirror: abdullaharif381/urdu-common-voice-2025 (CV 21.0) is
clips-only — no validated.tsv / train.tsv / transcripts at all (verified
2026-11-13 via single-file 404s), so it is unusable for ASR. The cookiefinder
mirror has the full release layout (clips/ + validated.tsv + train/test/dev).

Usage:
    python scripts/download_cv_urdu_validated.py [--clips 9500] [--threads 8]

Output: data/raw/ur-validated/validated.tsv + data/raw/ur-validated/clips/*.mp3
Then run: python scripts/prep_common_voice_kaggle.py --src data/raw/ur-validated --lang hi --hours 10
"""
import argparse
import csv
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

csv.field_size_limit(sys.maxsize)

from kaggle.api.kaggle_api_extended import KaggleApi

DATASET = "cookiefinder/mozilla-common-voice-urdu"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_tls = threading.local()


def get_api():
    if not hasattr(_tls, "api"):
        api = KaggleApi()
        api.authenticate()
        _tls.api = api
    return _tls.api


def download_one(args):
    path, out_dir = args
    for attempt in range(3):
        try:
            api = get_api()
            api.dataset_download_file(DATASET, "clips/" + path, path=out_dir, quiet=True)
            return True
        except Exception as e:
            time.sleep(2 ** attempt)
    print(f"  FAILED after 3 tries: {path}")
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=int, default=9500)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--tsv", default=os.path.join(PROJECT_ROOT, "data", "raw", "ur21-check", "validated.tsv"))
    ap.add_argument("--out", default=os.path.join(PROJECT_ROOT, "data", "raw", "ur-validated"))
    args = ap.parse_args()

    clips_dir = os.path.join(args.out, "clips")
    os.makedirs(clips_dir, exist_ok=True)
    # copy validated.tsv alongside (prep script expects it next to clips/)
    import shutil
    shutil.copy(args.tsv, os.path.join(args.out, "validated.tsv"))

    with open(args.tsv, encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        paths = [row["path"] for i, row in enumerate(reader) if i < args.clips]
    print(f"downloading {len(paths)} validated clips with {args.threads} threads ...")

    t0 = time.time()
    done, ok = 0, 0
    with ThreadPoolExecutor(max_workers=args.threads) as ex:
        for success in ex.map(download_one, [(p, args.out) for p in paths]):
            done += 1
            ok += 1 if success else 0
            if done % 1000 == 0:
                print(f"  {done}/{len(paths)} in {time.time()-t0:.0f}s", flush=True)
    print(f"DONE: {ok}/{len(paths)} clips in {time.time()-t0:.0f}s -> {clips_dir}")


if __name__ == "__main__":
    main()
