"""Training helpers: seeding, LR schedule, checkpoints, WER eval."""

from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path

import jiwer
import torch

from .decoding import greedy_decode_utterance
from .tokenizer import to_wer_text


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass


def build_scheduler(optimizer, warmup_steps: int, total_steps: int, min_lr_ratio: float):
    """Linear warmup, then cosine decay to min_lr_ratio * peak."""

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def _atomic_torch_save(state: dict, path: Path) -> None:
    """Save via temp file + atomic rename, so a kill mid-write (e.g. a
    Kaggle 12 h session timeout) can never leave a half-written checkpoint."""
    tmp = path.parent / (path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


_CKPT_RE = re.compile(r"^ckpt-(\d+)\.pt$")


def _prune_numbered_checkpoints(out_dir: Path, keep: int = 2) -> None:
    """Keep only the `keep` most recent ckpt-<step>.pt files."""
    numbered = []
    for p in out_dir.glob("ckpt-*.pt"):
        m = _CKPT_RE.match(p.name)
        if m:
            numbered.append((int(m.group(1)), p))
    numbered.sort()
    for _, p in numbered[:-keep]:
        try:
            p.unlink()
        except OSError:
            pass


def save_checkpoint(path, model, optimizer, scheduler, step: int, epoch: int, best_wer: float, cfg) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "step": step,
        "epoch": epoch,
        "best_wer": best_wer,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "config": dict(cfg),
    }
    _atomic_torch_save(state, path)
    # Numbered backup for last.pt saves (every save_every steps): if last.pt
    # is ever unreadable, resume from the newest ckpt-<step>.pt instead.
    if path.name == "last.pt":
        _atomic_torch_save(state, path.parent / f"ckpt-{step:06d}.pt")
        _prune_numbered_checkpoints(path.parent, keep=2)


def load_checkpoint(path, model, optimizer=None, scheduler=None, device="cpu") -> dict:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    return ckpt


@torch.no_grad()
def evaluate_wer(model, val_loader, tokenizer, device, max_utterances: int | None = None) -> dict:
    """Greedy-decode val utterances; return overall + per-language WER.

    For zh, WER is computed on space-separated characters (= CER).
    """
    model.eval()
    refs: list[str] = []
    hyps: list[str] = []
    per_lang: dict[str, dict[str, list[str]]] = {}
    n = 0
    for batch in val_loader:
        if max_utterances is not None and n >= max_utterances:
            break
        mel = batch["mel"][0, : int(batch["mel_lengths"][0])].to(device)
        lang = batch["langs"][0]
        text, _, _ = greedy_decode_utterance(
            model, mel, int(batch["lang_ids"][0]), tokenizer, device
        )
        ref = to_wer_text(batch["transcripts"][0], lang)
        hyp = to_wer_text(text, lang)
        refs.append(ref)
        hyps.append(hyp)
        per_lang.setdefault(lang, {"refs": [], "hyps": []})
        per_lang[lang]["refs"].append(ref)
        per_lang[lang]["hyps"].append(hyp)
        n += 1
    result = {
        "n": n,
        "wer": jiwer.wer(refs, hyps) if refs else 1.0,
        "per_language": {
            lang: jiwer.wer(d["refs"], d["hyps"]) for lang, d in per_lang.items()
        },
        "per_language_n": {lang: len(d["refs"]) for lang, d in per_lang.items()},
    }
    return result


class JsonlLogger:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, record: dict) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
