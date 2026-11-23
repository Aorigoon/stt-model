"""Manifest dataset: JSONL with {"path", "transcript", "lang", "duration"}.

The model code is data-agnostic: it only assumes this manifest format
(see DATA_MANIFEST.md). Audio is loaded with soundfile, resampled to
16 kHz mono if needed, and converted to log-Mel on the fly.
"""

from __future__ import annotations

import json
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import DataLoader, Dataset

from .frontend import MelFrontend


def read_manifest(path: str | Path) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class ManifestDataset(Dataset):
    def __init__(self, manifest_path: str | Path, tokenizer, cfg, validate_files: bool = True):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.frontend = MelFrontend(cfg)
        self.lang_to_id = {lang: i for i, lang in enumerate(cfg.model.languages)}
        self.sample_rate = cfg.frontend.sample_rate
        self._resamplers: dict[int, torchaudio.transforms.Resample] = {}
        rows = read_manifest(manifest_path)
        self.rows: list[dict] = []
        skipped = 0
        for row in rows:
            if validate_files and not Path(row["path"]).exists():
                skipped += 1
                continue
            if row["lang"] not in self.lang_to_id:
                skipped += 1
                continue
            self.rows.append(row)
        if skipped:
            print(f"[data] skipped {skipped} rows from {manifest_path} (missing file or unknown lang)")
        print(f"[data] {len(self.rows)} utterances from {manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _load_waveform(self, path: str) -> torch.Tensor:
        wav, sr = sf.read(path, dtype="float32", always_2d=False)
        wav = torch.from_numpy(wav)
        if wav.dim() == 2:  # stereo -> mono
            wav = wav.mean(dim=1)
        if sr != self.sample_rate:
            if sr not in self._resamplers:
                self._resamplers[sr] = torchaudio.transforms.Resample(sr, self.sample_rate)
            wav = self._resamplers[sr](wav)
        return wav

    def __getitem__(self, idx: int) -> dict:
        row = self.rows[idx]
        wav = self._load_waveform(row["path"])
        mel = self.frontend(wav)  # (T, n_mels)
        target = torch.tensor(self.tokenizer.encode(row["transcript"]), dtype=torch.long)
        return {
            "mel": mel,
            "mel_length": mel.shape[0],
            "target": target,
            "target_length": target.shape[0],
            "lang_id": self.lang_to_id[row["lang"]],
            "lang": row["lang"],
            "transcript": row["transcript"],
        }


def make_collate_fn(pad_id: int):
    def collate(batch: list[dict]) -> dict:
        max_mel = max(b["mel_length"] for b in batch)
        max_tgt = max(b["target_length"] for b in batch)
        n_mels = batch[0]["mel"].shape[1]
        mel = torch.zeros(len(batch), max_mel, n_mels)
        targets = torch.full((len(batch), max_tgt), pad_id, dtype=torch.long)
        mel_lengths = torch.zeros(len(batch), dtype=torch.long)
        target_lengths = torch.zeros(len(batch), dtype=torch.long)
        lang_ids = torch.zeros(len(batch), dtype=torch.long)
        for i, b in enumerate(batch):
            mel[i, : b["mel_length"]] = b["mel"]
            targets[i, : b["target_length"]] = b["target"]
            mel_lengths[i] = b["mel_length"]
            target_lengths[i] = b["target_length"]
            lang_ids[i] = b["lang_id"]
        return {
            "mel": mel,
            "mel_lengths": mel_lengths,
            "targets": targets,
            "target_lengths": target_lengths,
            "lang_ids": lang_ids,
            "langs": [b["lang"] for b in batch],
            "transcripts": [b["transcript"] for b in batch],
        }

    return collate


def build_dataloaders(cfg, tokenizer, train_manifest, val_manifest=None):
    """Build train/val loaders. val_manifest may be None (no val loader)."""
    collate = make_collate_fn(tokenizer.pad_id)
    train_ds = ManifestDataset(train_manifest, tokenizer, cfg)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=cfg.training.num_workers,
        collate_fn=collate,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = None
    if val_manifest is not None:
        val_ds = ManifestDataset(val_manifest, tokenizer, cfg)
        val_loader = DataLoader(
            val_ds,
            batch_size=1,  # greedy decode is per-utterance
            shuffle=False,
            num_workers=0,
            collate_fn=collate,
        )
    return train_loader, val_loader
