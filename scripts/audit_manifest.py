#!/usr/bin/env python3
"""Audit + clean Phase-1 manifests (mandatory before any training).

For each manifest in data/processed/<lang>/manifest.jsonl, checks every row:
  (a) empty / whitespace-only transcript
  (b) duplicate transcript (normalized: strip + collapse whitespace)
  (c) duration outlier: actual decoded duration <0.5 s or >30 s
      (manifest duration is also corrected to the actual value if it
      differs by >0.25 s)
  (d) missing audio file
  (e) corrupt / unreadable audio (full decode of every file)
  (f) sample rate != 16 kHz or channels != 1
  (g) hi only: near-silent clip (RMS < 0.005 or >95% of samples ~silent)

With --fix (default): drops bad rows, deletes their audio files, rewrites
the manifest clean, keeps the original as manifest.jsonl.bak, and writes a
per-language drop log. Without --fix it only reports.

Usage:
    python scripts/audit_manifest.py [--lang en] [--no-fix] [--all]
    python scripts/audit_manifest.py --all --fix   # audit + clean everything
"""
import argparse
import json
import os
import shutil

import numpy as np
import soundfile as sf

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LANGS = ["en", "zh", "hi", "es", "ar"]
MIN_DUR, MAX_DUR = 0.5, 30.0
RMS_FLOOR = 0.005
SILENT_FRAC = 0.95


def norm_text(t: str) -> str:
    return " ".join(t.split())


def audit_lang(lang: str, fix: bool, rms_check: bool):
    mdir = os.path.join(PROJECT_ROOT, "data", "processed", lang)
    mpath = os.path.join(mdir, "manifest.jsonl")
    rows = [json.loads(l) for l in open(mpath, encoding="utf-8") if l.strip()]
    counts = {"checked": len(rows), "empty": 0, "duplicate": 0, "outlier": 0,
              "missing": 0, "corrupt": 0, "format": 0, "silent": 0,
              "dur_corrected": 0}
    dropped = []  # (path, reason)
    kept = []
    seen_texts = set()
    seen_paths = set()

    for r in rows:
        path, txt = r["path"], r.get("transcript", "")
        # (a) empty transcript
        if not norm_text(txt):
            counts["empty"] += 1
            dropped.append((path, "empty transcript"))
            continue
        # (b) duplicate transcript
        nt = norm_text(txt)
        if nt in seen_texts:
            counts["duplicate"] += 1
            dropped.append((path, "duplicate transcript"))
            continue
        seen_texts.add(nt)
        # (b2) duplicate audio path (two rows, one file — must not happen)
        if path in seen_paths:
            counts["duplicate"] += 1
            dropped.append((path, "duplicate audio path"))
            continue
        seen_paths.add(path)
        # (d) missing file
        if not os.path.exists(path):
            counts["missing"] += 1
            dropped.append((path, "missing file"))
            continue
        # (e)+(f) full decode + format check
        try:
            info = sf.info(path)
            if info.samplerate != 16000 or info.channels != 1:
                counts["format"] += 1
                dropped.append((path, f"bad format sr={info.samplerate} ch={info.channels}"))
                continue
            data, sr = sf.read(path, dtype="float32", always_2d=False)
        except Exception as e:
            counts["corrupt"] += 1
            dropped.append((path, f"unreadable: {e}"))
            continue
        actual_dur = len(data) / sr
        # (c) duration outlier (on ACTUAL duration)
        if actual_dur < MIN_DUR or actual_dur > MAX_DUR:
            counts["outlier"] += 1
            dropped.append((path, f"duration outlier {actual_dur:.2f}s"))
            continue
        if abs(r.get("duration", 0) - actual_dur) > 0.25:
            counts["dur_corrected"] += 1
            r["duration"] = round(actual_dur, 3)
        # (g) silence check (hi only by default)
        if rms_check and data.size:
            rms = float(np.sqrt(np.mean(data.astype(np.float64) ** 2)))
            silent_frac = float(np.mean(np.abs(data) < 0.005))
            if rms < RMS_FLOOR or silent_frac > SILENT_FRAC:
                counts["silent"] += 1
                dropped.append((path, f"near-silent rms={rms:.4f} silent_frac={silent_frac:.2f}"))
                continue
        kept.append(r)

    total_dropped = len(dropped)
    final_hours = sum(r["duration"] for r in kept) / 3600.0
    if fix:
        bak = mpath + ".bak"
        shutil.copy(mpath, bak)
        with open(mpath, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        log_path = os.path.join(mdir, "audit_dropped.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for p, why in dropped:
                f.write(f"{why}\t{p}\n")
        for p, _ in dropped:  # remove orphaned audio of dropped rows
            try:
                os.remove(p)
            except OSError:
                pass

    print(f"[{lang}] checked={counts['checked']} empty={counts['empty']} "
          f"dup={counts['duplicate']} outlier={counts['outlier']} "
          f"missing={counts['missing']} corrupt={counts['corrupt']} "
          f"format={counts['format']} silent={counts['silent']} "
          f"dur_fixed={counts['dur_corrected']} -> dropped={total_dropped} "
          f"kept={len(kept)} ({final_hours:.2f}h)" + (" [FIXED]" if fix else " [DRY RUN]"))
    return {"lang": lang, **counts, "dropped": total_dropped,
            "kept": len(kept), "final_hours": round(final_hours, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=LANGS, help="single language (default: all)")
    ap.add_argument("--all", action="store_true", help="audit all languages")
    ap.add_argument("--fix", action="store_true", default=True)
    ap.add_argument("--no-fix", dest="fix", action="store_false")
    ap.add_argument("--rms-all", action="store_true",
                    help="run the silence check on every language, not just hi")
    args = ap.parse_args()

    langs = [args.lang] if args.lang else LANGS
    report = []
    for lang in langs:
        mpath = os.path.join(PROJECT_ROOT, "data", "processed", lang, "manifest.jsonl")
        if not os.path.exists(mpath):
            print(f"[{lang}] no manifest yet, skipped")
            continue
        report.append(audit_lang(lang, fix=args.fix,
                                 rms_check=(lang == "hi" or args.rms_all)))
    out = os.path.join(PROJECT_ROOT, "data", "processed", "audit_report.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
