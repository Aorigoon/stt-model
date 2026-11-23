"""Shared helpers for STT Phase-1 data prep.

All prep scripts write:
  - 16 kHz mono 16-bit WAV files under data/processed/<lang>/
  - one JSONL manifest per language: data/processed/<lang>/manifest.jsonl
    {"path": <ABSOLUTE path>, "transcript": <text>,
     "lang": "en|zh|hi|es|ar", "duration": <seconds float>}
    (Absolute paths per the DATA_MANIFEST.md contract the model code reads.)
"""
import json
import os
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from fractions import Fraction

TARGET_SR = 16000


def resample_to_16k(data: np.ndarray, sr: int) -> np.ndarray:
    """Resample mono float audio to 16 kHz (no-op if already 16 kHz)."""
    if sr == TARGET_SR:
        return data
    frac = Fraction(TARGET_SR, sr)
    return resample_poly(data, frac.numerator, frac.denominator).astype(np.float32)


def write_wav_16k(path: str, data: np.ndarray, sr: int) -> float:
    """Write mono audio as 16 kHz 16-bit WAV. Returns duration in seconds."""
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = resample_to_16k(np.asarray(data, dtype=np.float32), sr)
    peak = np.max(np.abs(data)) if data.size else 0.0
    if peak > 0.99:  # avoid clipping after resampling overshoot
        data = data * (0.99 / peak)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, data, TARGET_SR, subtype="PCM_16")
    return len(data) / TARGET_SR


def read_audio_any(path: str):
    """Read an audio file with soundfile (wav/flac/ogg). Returns (data, sr)."""
    data, sr = sf.read(path, dtype="float32", always_2d=False)
    return data, sr


def ffmpeg_bytes_to_wav16k(data: bytes, dst: str) -> float:
    """Decode audio bytes (opus/flac/mp3/...) from memory to 16 kHz mono WAV.

    Uses the ffmpeg CLI with stdin/stdout pipes. Returns duration in seconds.
    """
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", "pipe:0",
           "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst]
    subprocess.run(cmd, input=data, check=True, capture_output=True)
    info = sf.info(dst)
    return info.duration


def ffmpeg_mp3_to_wav16k(src: str, dst: str) -> float:
    """Convert an mp3 (or any ffmpeg-readable file) to 16 kHz mono WAV.

    Returns duration in seconds. Raises on failure.
    """
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", src,
           "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", dst]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    info = sf.info(dst)
    return info.duration


def append_manifest(fh, rel_path: str, transcript: str, lang: str, duration: float):
    rec = {"path": rel_path, "transcript": transcript.strip(),
           "lang": lang, "duration": round(duration, 3)}
    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def manifest_stats(manifest_path: str):
    """Return (n_utterances, total_hours) for a JSONL manifest."""
    n, secs = 0, 0.0
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n += 1
            secs += rec["duration"]
    return n, secs / 3600.0
