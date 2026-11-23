#!/usr/bin/env python3
"""Transcribe a few sample clips with a checkpoint (streaming decode).

Prints + saves expected vs predicted text side by side, with per-clip
decode time and RTF. Usage:
    python eval_s1/transcribe_samples.py --checkpoint checkpoints/s1/runs/v0-s1/best.pt \
        --manifest eval_s1/samples.jsonl --output eval_s1/samples_result.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import read_manifest
from src.decoding import StreamingDecoder
from src.model.transducer import StreamingTransducer
from src.tokenizer import CharTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--vocab", default="kaggle_upload/vocab.json")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = "cpu"
    tokenizer = CharTokenizer.load(args.vocab)
    model = StreamingTransducer(cfg, tokenizer.vocab_size).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    print(f"[transcribe] loaded {args.checkpoint} (step {ckpt.get('step')}, "
          f"epoch {ckpt.get('epoch')})")
    model.eval()

    chunk_samples = cfg.model.chunk_ms * cfg.frontend.sample_rate // 1000
    rows = read_manifest(args.manifest)
    results = []
    t_all = time.perf_counter()
    for row in rows:
        wav, sr = sf.read(row["path"], dtype="float32", always_2d=False)
        assert sr == cfg.frontend.sample_rate
        wav = torch.from_numpy(wav)
        duration_s = wav.numel() / sr
        dec = StreamingDecoder(model, tokenizer, cfg, device, row["lang"])
        t0 = time.perf_counter()
        for i in range(0, wav.numel(), chunk_samples):
            dec.feed_pcm(wav[i:i + chunk_samples])
        final = dec.finalize()
        dt = time.perf_counter() - t0
        text = final["text"] if isinstance(final, dict) else str(final)
        rec = {
            "lang": row["lang"],
            "path": row["path"],
            "duration_s": round(duration_s, 2),
            "expected": row["transcript"],
            "predicted": text,
            "decode_s": round(dt, 2),
            "rtf": round(dt / duration_s, 3),
        }
        results.append(rec)
        print(f"\n[{row['lang']}] {duration_s:.1f}s clip, decode {dt:.1f}s (RTF {dt/duration_s:.2f})")
        print(f"  EXPECTED : {row['transcript']}")
        print(f"  PREDICTED: {text!r}")
    print(f"\n[transcribe] total {time.perf_counter() - t_all:.1f}s for {len(results)} clips")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump({"checkpoint": args.checkpoint, "samples": results},
                      fh, indent=2, ensure_ascii=False)
        print(f"[transcribe] wrote {args.output}")


if __name__ == "__main__":
    main()
