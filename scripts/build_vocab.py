#!/usr/bin/env python3
"""Build the character vocab from training manifests.

Usage:
    python scripts/build_vocab.py --manifest data/train.jsonl \
        --output vocab.json --max-vocab 4096
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import read_manifest
from src.tokenizer import build_vocab


def main():
    ap = argparse.ArgumentParser(description="Build character vocab from manifests")
    ap.add_argument("--manifest", action="append", required=True, help="train manifest(s) (JSONL)")
    ap.add_argument("--output", required=True, help="output vocab JSON path")
    ap.add_argument("--max-vocab", type=int, default=4096)
    ap.add_argument("--min-count", type=int, default=1)
    args = ap.parse_args()

    transcripts = []
    for path in args.manifest:
        rows = read_manifest(path)
        transcripts.extend(r["transcript"] for r in rows)
        print(f"[vocab] {len(rows)} transcripts from {path}")
    tok = build_vocab(transcripts, max_vocab=args.max_vocab, min_count=args.min_count)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    tok.save(args.output)
    print(f"[vocab] wrote {tok.vocab_size} tokens to {args.output}")
    print(f"[vocab] sample: {tok.tokens[:20]}")


if __name__ == "__main__":
    main()
