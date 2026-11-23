#!/usr/bin/env python3
"""Evaluate a checkpoint: WER (overall + per language) + latency.

WER: greedy decode of a manifest, jiwer WER. For zh the text is
space-separated characters first, so the reported number is CER.

Latency (Moonshine's definition): time from VAD end-of-segment to text
returned, audio already in memory, model only -- no mic, no screen.
VAD is simulated: the end of the audio file is the VAD end. We stream
the utterance in 80 ms chunks (untimed) and time only the final chunk
+ finalize(), i.e. the work that happens after the user stops speaking.
Also reports RTF (total streaming decode time / audio duration).

Usage:
    python scripts/evaluate.py --config configs/base.yaml \
        --checkpoint runs/base/best.pt --vocab runs/base/vocab.json \
        --manifest data/val.jsonl --output eval.json
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.decoding import StreamingDecoder
from src.model.transducer import StreamingTransducer
from src.tokenizer import CharTokenizer
from src.train_utils import evaluate_wer


def measure_latency(model, tokenizer, cfg, device, rows, max_utterances=20):
    """Moonshine-style latency on up to max_utterances utterances.

    Returns dict with final-chunk latency stats (ms) and RTF.
    """
    chunk_samples = cfg.model.chunk_ms * cfg.frontend.sample_rate // 1000
    latencies_ms = []
    rtfs = []
    for row in rows[:max_utterances]:
        wav, sr = sf.read(row["path"], dtype="float32", always_2d=False)
        assert sr == cfg.frontend.sample_rate, f"{row['path']}: sr {sr} != 16000"
        wav = torch.from_numpy(wav)
        duration_s = wav.numel() / sr

        # Warm-up + full streaming pass for RTF.
        dec = StreamingDecoder(model, tokenizer, cfg, device, row["lang"])
        t_start = time.perf_counter()
        for i in range(0, wav.numel(), chunk_samples):
            dec.feed_pcm(wav[i : i + chunk_samples])
        dec.finalize()
        rtfs.append((time.perf_counter() - t_start) / duration_s)

        # Timed pass: feed all but the last chunk, then time the final
        # chunk + finalize (the work after VAD end).
        dec = StreamingDecoder(model, tokenizer, cfg, device, row["lang"])
        chunks = [wav[i : i + chunk_samples] for i in range(0, wav.numel(), chunk_samples)]
        for ch in chunks[:-1]:
            dec.feed_pcm(ch)
        t0 = time.perf_counter()
        if chunks:
            dec.feed_pcm(chunks[-1])
        dec.finalize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_ms.sort()
    return {
        "n": len(latencies_ms),
        "final_chunk_latency_ms": {
            "mean": statistics.mean(latencies_ms),
            "p50": statistics.median(latencies_ms),
            "p90": latencies_ms[int(0.9 * (len(latencies_ms) - 1))] if latencies_ms else None,
            "max": max(latencies_ms) if latencies_ms else None,
        },
        "rtf": {
            "mean": statistics.mean(rtfs) if rtfs else None,
            "max": max(rtfs) if rtfs else None,
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate checkpoint: WER + latency")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="checkpoint (random init if omitted)")
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--output", default=None, help="JSON output path")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-utterances", type=int, default=None, help="cap WER utterances")
    ap.add_argument("--latency-utterances", type=int, default=20)
    ap.add_argument("--no-latency", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = CharTokenizer.load(args.vocab)
    model = StreamingTransducer(cfg, tokenizer.vocab_size).to(device)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[eval] loaded checkpoint {args.checkpoint} (step {ckpt.get('step')})")
    else:
        print("[eval] WARNING: no checkpoint given, evaluating a RANDOMLY INITIALISED model")
    model.eval()

    from src.data import ManifestDataset, make_collate_fn
    from torch.utils.data import DataLoader

    val_ds = ManifestDataset(args.manifest, tokenizer, cfg)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0,
                            collate_fn=make_collate_fn(tokenizer.pad_id))
    wer = evaluate_wer(model, val_loader, tokenizer, device, args.max_utterances)
    print(f"[eval] WER: {wer['wer']:.4f} on {wer['n']} utterances")
    for lang, w in sorted(wer["per_language"].items()):
        print(f"[eval]   {lang}: {w:.4f} (n={wer['per_language_n'][lang]})")

    result = {"wer": wer, "device": device}
    if not args.no_latency:
        from src.data import read_manifest

        rows = read_manifest(args.manifest)
        lat = measure_latency(model, tokenizer, cfg, device, rows, args.latency_utterances)
        print(f"[eval] final-chunk latency (VAD end -> text): "
              f"mean {lat['final_chunk_latency_ms']['mean']:.1f} ms, "
              f"p50 {lat['final_chunk_latency_ms']['p50']:.1f} ms, "
              f"p90 {lat['final_chunk_latency_ms']['p90']:.1f} ms (n={lat['n']})")
        print(f"[eval] RTF: mean {lat['rtf']['mean']:.3f}, max {lat['rtf']['max']:.3f}")
        result["latency"] = lat

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
        print(f"[eval] wrote {args.output}")


if __name__ == "__main__":
    main()
