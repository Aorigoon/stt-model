#!/usr/bin/env python3
"""Kaggle-ready training script for the streaming multilingual RNN-T.

Usage:
    python scripts/train.py --config configs/base.yaml \
        --manifest data/train.jsonl --val-manifest data/val.jsonl \
        --vocab vocab.json --output-dir runs/base

Notes:
- --vocab is optional: if omitted, the vocab is built from the train
  manifest and saved to <output-dir>/vocab.json.
- --val-manifest is optional: if omitted, the train manifest is split by
  config val_fraction (seeded); the split manifests are saved to the
  output dir for reproducibility.
- --max-steps caps training (useful for Kaggle sessions and smoke tests).
- Checkpoints: last.pt (every save_every steps), best.pt (best val WER),
  final.pt (end of training). Resume with --resume <path>.
"""
import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import build_dataloaders, read_manifest
from src.model.transducer import StreamingTransducer
from src.rnnt_loss import rnnt_loss
from src.tokenizer import CharTokenizer, build_vocab
from src.train_utils import (
    JsonlLogger,
    build_scheduler,
    evaluate_wer,
    load_checkpoint,
    save_checkpoint,
    set_seed,
)


def split_manifest(rows, val_fraction: float, seed: int):
    rng = random.Random(seed)
    idx = list(range(len(rows)))
    rng.shuffle(idx)
    n_val = max(1, int(len(rows) * val_fraction)) if len(rows) > 1 else 0
    val_idx = set(idx[:n_val])
    train_rows = [r for i, r in enumerate(rows) if i not in val_idx]
    val_rows = [r for i, r in enumerate(rows) if i in val_idx]
    return train_rows, val_rows


def write_manifest(rows, path):
    import json

    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Train streaming multilingual RNN-T")
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", required=True, help="train manifest (JSONL)")
    ap.add_argument("--val-manifest", default=None, help="val manifest (JSONL)")
    ap.add_argument("--vocab", default=None, help="vocab JSON (built from train if omitted)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--resume", default=None, help="checkpoint to resume from")
    ap.add_argument("--max-steps", type=int, default=None, help="override config max_steps")
    ap.add_argument("--epochs", type=int, default=None, help="override config epochs")
    ap.add_argument("--device", default=None, help="cuda|cpu (default: cuda if available)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.training.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device: {device}")

    # --- vocab ---------------------------------------------------------
    if args.vocab:
        tokenizer = CharTokenizer.load(args.vocab)
    else:
        rows = read_manifest(args.manifest)
        tokenizer = build_vocab(
            [r["transcript"] for r in rows], max_vocab=cfg.model.vocab_size
        )
        tokenizer.save(out_dir / "vocab.json")
        print(f"[train] built vocab ({tokenizer.vocab_size} tokens) -> {out_dir / 'vocab.json'}")
    print(f"[train] vocab size: {tokenizer.vocab_size}")

    # --- manifests -----------------------------------------------------
    train_manifest = args.manifest
    val_manifest = args.val_manifest
    if val_manifest is None:
        rows = read_manifest(args.manifest)
        train_rows, val_rows = split_manifest(rows, cfg.training.val_fraction, cfg.training.seed)
        train_manifest = str(out_dir / "train_split.jsonl")
        val_manifest = str(out_dir / "val_split.jsonl")
        write_manifest(train_rows, train_manifest)
        write_manifest(val_rows, val_manifest)
        print(f"[train] split {len(rows)} rows -> {len(train_rows)} train / {len(val_rows)} val")

    train_loader, val_loader = build_dataloaders(cfg, tokenizer, train_manifest, val_manifest)

    # --- model / optimizer ---------------------------------------------
    model = StreamingTransducer(cfg, tokenizer.vocab_size).to(device)
    counts = model.count_parameters()
    print(f"[train] params: total {counts['total']:,} ({counts['total'] / 1e6:.2f}M) | "
          f"encoder {counts['encoder_shared']:,} | adapters {counts['adapters']:,} "
          f"({counts['adapters_per_language']:,} per lang) | predictor {counts['predictor']:,} | "
          f"joint {counts['joint']:,}")
    model.encoder.grad_checkpointing = bool(cfg.training.grad_checkpointing)

    tr = cfg.training
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tr.lr, betas=tuple(tr.betas), eps=tr.eps,
        weight_decay=tr.weight_decay,
    )
    steps_per_epoch = len(train_loader) // max(1, tr.grad_accum)
    max_steps = args.max_steps if args.max_steps is not None else tr.max_steps
    epochs = args.epochs if args.epochs is not None else tr.epochs
    total_steps = epochs * max(1, steps_per_epoch)
    if max_steps is not None:
        total_steps = min(total_steps, max_steps)
    scheduler = build_scheduler(optimizer, tr.warmup_steps, total_steps, tr.min_lr_ratio)
    print(f"[train] steps/epoch: {steps_per_epoch}, total optimizer steps: {total_steps}")

    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(tr.amp_dtype)
    use_amp = amp_dtype is not None
    scaler = None
    if use_amp and device == "cuda" and amp_dtype == torch.float16:
        scaler = torch.amp.GradScaler("cuda")
    print(f"[train] AMP: {tr.amp_dtype or 'off'}, grad checkpointing: {tr.grad_checkpointing}, "
          f"grad accum: {tr.grad_accum}")

    start_step = 0
    start_epoch = 0
    best_wer = float("inf")
    if args.resume:
        ckpt = load_checkpoint(args.resume, model, optimizer, scheduler, device=device)
        start_step = ckpt["step"]
        start_epoch = ckpt["epoch"]
        best_wer = ckpt.get("best_wer", float("inf"))
        print(f"[train] resumed from {args.resume} at step {start_step} (best WER {best_wer:.4f})")

    logger = JsonlLogger(out_dir / "train_log.jsonl")
    step = start_step
    micro = 0
    loss_accum = 0.0
    loss_count = 0
    t0 = time.time()
    done = False

    model.train()
    for epoch in range(start_epoch, epochs):
        if done:
            break
        for batch in train_loader:
            if step >= total_steps:
                done = True
                break
            mel = batch["mel"].to(device)
            mel_lengths = batch["mel_lengths"].to(device)
            targets = batch["targets"].to(device)
            target_lengths = batch["target_lengths"].to(device)
            lang_ids = batch["lang_ids"].to(device)

            ctx = torch.autocast(device_type=device, dtype=amp_dtype) if use_amp else _nullcontext()
            with ctx:
                logits, enc_lengths, _ = model(mel, mel_lengths, targets, target_lengths, lang_ids)
                loss = rnnt_loss(logits, targets, enc_lengths, target_lengths) / tr.grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            loss_accum += loss.item() * tr.grad_accum
            loss_count += 1
            micro += 1

            if micro % tr.grad_accum == 0:
                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tr.grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1

                if step % tr.log_every_steps == 0 or step == 1:
                    avg_loss = loss_accum / max(1, loss_count)
                    lr = scheduler.get_last_lr()[0]
                    elapsed = time.time() - t0
                    print(f"[train] step {step}/{total_steps} epoch {epoch} "
                          f"loss {avg_loss:.4f} lr {lr:.2e} elapsed {elapsed:.0f}s")
                    logger.log({"step": step, "epoch": epoch, "loss": avg_loss, "lr": lr})
                    loss_accum = 0.0
                    loss_count = 0

                if step % tr.save_every_steps == 0:
                    save_checkpoint(out_dir / "last.pt", model, optimizer, scheduler, step, epoch, best_wer, cfg)
                    print(f"[train] checkpoint saved (step {step})")

                if tr.wer_every_steps and step % tr.wer_every_steps == 0 and val_loader is not None:
                    wer = evaluate_wer(model, val_loader, tokenizer, device, tr.wer_max_utterances)
                    model.train()
                    print(f"[train] val WER @ step {step}: {wer['wer']:.4f} "
                          f"(per-lang: { {k: round(v, 4) for k, v in wer['per_language'].items()} })")
                    logger.log({"step": step, "val_wer": wer["wer"], "val_per_language": wer["per_language"]})
                    if wer["wer"] < best_wer:
                        best_wer = wer["wer"]
                        save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, step, epoch, best_wer, cfg)
                        print(f"[train] new best WER {best_wer:.4f} -> best.pt")

    # --- final eval + save ----------------------------------------------
    final_wer = None
    if val_loader is not None:
        final_wer = evaluate_wer(model, val_loader, tokenizer, device, tr.wer_max_utterances)
        print(f"[train] FINAL val WER: {final_wer['wer']:.4f} "
              f"(per-lang: { {k: round(v, 4) for k, v in final_wer['per_language'].items()} })")
        logger.log({"step": step, "final_val_wer": final_wer["wer"],
                    "final_per_language": final_wer["per_language"]})
        if final_wer["wer"] < best_wer:
            best_wer = final_wer["wer"]
            save_checkpoint(out_dir / "best.pt", model, optimizer, scheduler, step, epoch, best_wer, cfg)
    save_checkpoint(out_dir / "final.pt", model, optimizer, scheduler, step, epoch, best_wer, cfg)
    print(f"[train] done: {step} steps in {time.time() - t0:.0f}s, best WER {best_wer:.4f}")
    print(f"[train] checkpoints + vocab + log in {out_dir}")


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *args):
        return False


if __name__ == "__main__":
    main()
