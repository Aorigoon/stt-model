#!/usr/bin/env python3
"""Print per-language + total hours/utterances/GB for processed manifests.

Usage: python scripts/manifest_stats.py
"""
import json
import os

import common

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGS = ["en", "zh", "hi", "es", "ar"]


def dir_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1e9


def main():
    tot_n, tot_h, tot_gb = 0, 0.0, 0.0
    print(f"{'lang':<6}{'utts':>8}{'hours':>9}{'GB':>8}")
    for lang in LANGS:
        d = os.path.join(PROJECT_ROOT, "data", "processed", lang)
        m = os.path.join(d, "manifest.jsonl")
        if not os.path.exists(m):
            print(f"{lang:<6}{'--':>8}{'--':>9}{'--':>8}  (no manifest yet)")
            continue
        n, h = common.manifest_stats(m)
        gb = dir_gb(d)
        tot_n += n
        tot_h += h
        tot_gb += gb
        print(f"{lang:<6}{n:>8}{h:>9.2f}{gb:>8.2f}")
    print(f"{'TOTAL':<6}{tot_n:>8}{tot_h:>9.2f}{tot_gb:>8.2f}")


if __name__ == "__main__":
    main()
