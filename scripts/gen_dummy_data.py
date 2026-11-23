#!/usr/bin/env python3
"""Generate SYNTHETIC dummy data for the smoke test.

Creates tiny sine/noise WAVs (16 kHz mono) with short fake transcripts in
all 5 languages, plus train/val manifests. This is NOT real training data:
it only exercises the full pipeline (load -> mel -> train -> decode).
Output goes to <project>/smoke/dummy/ (never into data/, which the data
track owns).

Usage:
    python scripts/gen_dummy_data.py [--output-dir smoke/dummy]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SR = 16000

# Short phrases per language. "hi" covers BOTH scripts of Hindustani:
# Devanagari (Hindi) and Arabic script (Urdu) -- one expert, two scripts.
PHRASES = {
    "en": ["hello world", "the quick brown fox", "good morning everyone", "this is a test",
           "how are you today", "see you tomorrow"],
    "zh": ["你好世界", "今天天气很好", "我喜欢学习", "这是一个测试", "明天见", "谢谢你"],
    "hi": ["नमस्ते दुनिया", "आज मौसम अच्छा है", "السلام علیکم", "آج موسم اچھا ہے",
           "यह एक परीक्षण है", "کل ملیں گے"],
    "es": ["hola mundo", "buenos días", "esto es una prueba", "cómo estás hoy",
           "hasta mañana", "muchas gracias"],
    "ar": ["مرحبا بالعالم", "اليوم الطقس جميل", "هذا اختبار", "كيف حالك اليوم",
           "أراك غدا", "شكرا لك"],
}


def synth_wav(rng: np.random.Generator, duration_s: float) -> np.ndarray:
    """Deterministic-ish sine sweep + noise, shaped like speech bursts."""
    n = int(duration_s * SR)
    t = np.arange(n) / SR
    f0 = rng.uniform(120, 300)
    f1 = rng.uniform(200, 600)
    freq = f0 + (f1 - f0) * (t / duration_s)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    tone = 0.5 * np.sin(phase)
    # Amplitude bursts (pseudo-syllables) + noise.
    bursts = 0.5 + 0.5 * np.sin(2 * np.pi * rng.uniform(2, 5) * t + rng.uniform(0, 6))
    wav = tone * bursts + 0.05 * rng.standard_normal(n)
    wav = wav / max(1e-6, np.abs(wav).max()) * 0.8
    return wav.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Generate synthetic dummy data")
    ap.add_argument("--output-dir", default=None,
                    help="output dir (default: <project>/smoke/dummy)")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_dir = Path(args.output_dir) if args.output_dir else root / "smoke" / "dummy"
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(1234)
    train_rows, val_rows = [], []
    for lang, phrases in PHRASES.items():
        for i, text in enumerate(phrases):
            dur = float(rng.uniform(0.8, 2.0))
            wav = synth_wav(rng, dur)
            name = f"{lang}_{i:02d}.wav"
            path = wav_dir / name
            sf.write(str(path), wav, SR)
            row = {"path": str(path), "transcript": text, "lang": lang, "duration": round(dur, 3)}
            # First 4 phrases per lang -> train, last 2 -> val.
            (train_rows if i < 4 else val_rows).append(row)

    for name, rows in (("train.jsonl", train_rows), ("val.jsonl", val_rows)):
        with open(out_dir / name, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[dummy] wrote {len(rows)} rows to {out_dir / name}")
    print(f"[dummy] {len(train_rows)} train + {len(val_rows)} val WAVs in {wav_dir}")


if __name__ == "__main__":
    main()
