#!/usr/bin/env python3
"""Print the parameter count of a model config (no training).

Usage:
    python scripts/count_params.py --config configs/base.yaml --vocab vocab.json
    python scripts/count_params.py --config configs/base.yaml  # uses config vocab_size
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.model.transducer import StreamingTransducer
from src.tokenizer import CharTokenizer


def main():
    ap = argparse.ArgumentParser(description="Count model parameters")
    ap.add_argument("--config", required=True)
    ap.add_argument("--vocab", default=None, help="vocab JSON (else config vocab_size)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.vocab:
        vocab_size = CharTokenizer.load(args.vocab).vocab_size
        print(f"[params] vocab from {args.vocab}: {vocab_size}")
    else:
        vocab_size = cfg.model.vocab_size
        print(f"[params] vocab from config placeholder: {vocab_size}")
    model = StreamingTransducer(cfg, vocab_size)
    counts = model.count_parameters()
    for k, v in counts.items():
        print(f"[params] {k}: {v:,} ({v / 1e6:.2f}M)")
    print(f"[params] TOTAL: {counts['total']:,} ({counts['total'] / 1e6:.2f}M)")


if __name__ == "__main__":
    main()
