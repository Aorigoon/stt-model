"""Log-Mel frontend, offline and streaming.

Framing (shared by training and inference, so there is no train/serve skew):
- 16 kHz audio, 25 ms window (400 samples), 10 ms hop (160 samples).
- center=False: frame i covers samples [i*160, i*160+400), i.e. audio
  [i*10 ms, i*10+25 ms). The 15 ms of lookahead past the frame start is
  part of the latency budget (see README.md).
- 80 Mel bins, log(mel + 1e-6). No CMVN in Phase 1 (documented TODO in
  README.md: global CMVN stats computed from the training set).

Streaming: Mel frames only depend on a local 25 ms window, so the
streaming frontend keeps the leftover PCM samples that do not yet make a
complete frame and emits frames as soon as their window is fully available.
"""

from __future__ import annotations

import torch
import torchaudio


def make_mel_transform(cfg) -> torchaudio.transforms.MelSpectrogram:
    fe = cfg.frontend
    # Invariant: torch.stft frames on n_fft, while the streaming frontend
    # computes frame boundaries from win_length. They must be equal or
    # streaming and offline framing silently diverge.
    assert fe.n_fft == fe.win_length, (
        f"frontend.n_fft ({fe.n_fft}) must equal frontend.win_length ({fe.win_length}) "
        "for streaming/offline framing to match"
    )
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=fe.sample_rate,
        n_fft=fe.n_fft,
        win_length=fe.win_length,
        hop_length=fe.hop_length,
        f_min=fe.f_min,
        f_max=fe.f_max,
        n_mels=fe.n_mels,
        center=False,
        power=2.0,
        norm=None,
    )


class MelFrontend:
    """Offline log-Mel: waveform (samples,) -> log-mel (T, n_mels)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.mel = make_mel_transform(cfg)

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: (samples,) float32, 16 kHz, mono.
        spec = self.mel(waveform)  # (n_mels, T)
        log_mel = torch.log(spec + 1e-6)
        return log_mel.transpose(0, 1).contiguous()  # (T, n_mels)

    @property
    def frame_duration_s(self) -> float:
        return self.cfg.frontend.hop_length / self.cfg.frontend.sample_rate


class StreamingMelFrontend:
    """Chunk-wise log-Mel with identical framing to MelFrontend.

    Feed raw PCM chunks (any length); frames are emitted as soon as their
    25 ms window is fully inside the buffered audio. Call ``flush()`` at
    end of stream to get the final (zero-padded) frame(s).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.mel = make_mel_transform(cfg)
        self.win = cfg.frontend.win_length
        self.hop = cfg.frontend.hop_length
        self._buf = torch.zeros(0, dtype=torch.float32)

    def reset(self) -> None:
        self._buf = torch.zeros(0, dtype=torch.float32)

    def feed(self, pcm: torch.Tensor) -> torch.Tensor:
        """Feed a PCM chunk (samples,). Returns new log-mel frames (T, 80)."""
        if pcm.numel() == 0:
            return torch.zeros(0, self.cfg.frontend.n_mels)
        x = torch.cat([self._buf, pcm.float()])
        n_frames = (x.numel() - self.win) // self.hop + 1
        if n_frames <= 0:
            self._buf = x
            return torch.zeros(0, self.cfg.frontend.n_mels)
        # Frames 0..n_frames-1 need samples up to (n_frames-1)*hop + win.
        seg = x[: (n_frames - 1) * self.hop + self.win]
        spec = self.mel(seg)  # (n_mels, n_frames)
        # Samples from n_frames*hop onward belong to future frames.
        self._buf = x[n_frames * self.hop :]
        return torch.log(spec + 1e-6).transpose(0, 1).contiguous()

    def flush(self) -> torch.Tensor:
        """Emit final frame(s) for the leftover samples (zero-padded)."""
        if self._buf.numel() == 0:
            return torch.zeros(0, self.cfg.frontend.n_mels)
        n = self._buf.numel()
        # Pad up to the next complete frame boundary.
        if n < self.win:
            total = self.win
        else:
            total = self.win + ((n - self.win) // self.hop + 1) * self.hop
        padded = torch.zeros(total, dtype=torch.float32)
        padded[:n] = self._buf
        self._buf = torch.zeros(0, dtype=torch.float32)
        spec = self.mel(padded)
        return torch.log(spec + 1e-6).transpose(0, 1).contiguous()
