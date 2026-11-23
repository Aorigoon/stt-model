#!/usr/bin/env python3
"""Merge the Hindustani (hi) manifest from its two parts.

Part 1 — VALIDATED: FLEURS ur_pk train (scripts/prep_fleurs.py output,
`manifest.validated.jsonl`, files `fleurs_ur_*.wav`).
Part 2 — UNVALIDATED: Kaggle mbilalcr07 Common Voice Urdu mirror
(`manifest.unvalidated.jsonl`, files `common_voice_ur_*.wav`). That mirror
has NO validated.tsv (confirmed: data/raw/ur-cv/ holds only metadata.csv +
wavs/), so its quality is unknown — it is kept ONLY because the audit
(scripts/audit_manifest.py, hi silence/RMS + duration + transcript checks)
filters it strictly. See DATA_MANIFEST.md for the honest caveat.

The merged manifest.jsonl lists validated rows FIRST so that the audit's
duplicate-transcript rule keeps the validated copy when a sentence appears
in both parts. Run the audit AFTER merging:
    python scripts/audit_manifest.py --lang hi --fix

Usage:
    python scripts/merge_hi_manifest.py
"""
import json
import os
import shutil

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HI_DIR = os.path.join(PROJECT_ROOT, "data", "processed", "hi")


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def hours(rows):
    return sum(r["duration"] for r in rows) / 3600.0


def main():
    validated_p = os.path.join(HI_DIR, "manifest.validated.jsonl")
    merged_p = os.path.join(HI_DIR, "manifest.jsonl")
    unval_p = os.path.join(HI_DIR, "manifest.unvalidated.jsonl")

    if not os.path.exists(validated_p):
        raise SystemExit("missing manifest.validated.jsonl — run prep_fleurs.py first")
    # The current manifest.jsonl IS the mbilalcr07 part; preserve it as the
    # unvalidated record before merging.
    if os.path.exists(merged_p) and not os.path.exists(unval_p):
        shutil.copy(merged_p, unval_p)
        print(f"saved mbilalcr07 part -> {unval_p}")
    elif os.path.exists(unval_p):
        print(f"using existing {unval_p}")

    val_rows = load(validated_p)
    unval_rows = load(unval_p)
    merged = val_rows + unval_rows
    with open(merged_p, "w", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"validated (FLEURS):   {len(val_rows)} rows, {hours(val_rows):.2f}h")
    print(f"unvalidated (CV mir): {len(unval_rows)} rows, {hours(unval_rows):.2f}h")
    print(f"merged manifest.jsonl: {len(merged)} rows, {hours(merged):.2f}h")


if __name__ == "__main__":
    main()
