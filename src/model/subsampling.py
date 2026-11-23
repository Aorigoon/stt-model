"""Causal 2D-conv subsampling (Conformer-style), full-sequence and streaming.

Two 3x3 conv layers, stride 2 in time and frequency: 10 ms mel frames ->
40 ms encoder frames, 80 mel bins -> 20 frequency bins, then a linear
projection from (d_model * 20) to d_model.

Causality: the time dimension is padded ONLY on the left (2 zero frames),
so output frame t depends on input frames [2t-2, 2t-1, 2t] -- no future
lookahead beyond the frame itself. Frequency is padded on both sides
(1, 1), which is fine because a whole frame is always available.

Streaming: each layer keeps a buffer of the last 1-2 input frames that
belong to the next output's receptive field. The buffer is initialised
with 2 zero frames, which reproduces the left padding of the first chunk.
Streaming output is bit-identical to the full-sequence forward (verified
in tests/test_streaming.py).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _StreamingConv2dLayer:
    """One stride-2 conv layer with a frame buffer for streaming.

    Stateful, batch size 1 only. The wrapped nn.Conv2d is shared with the
    full-sequence forward, so weights are identical.
    """

    def __init__(self, conv: nn.Conv2d, in_channels: int, in_freq: int):
        self.conv = conv
        self.in_channels = in_channels
        self.in_freq = in_freq
        self.reset()

    def reset(self) -> None:
        # Two zero frames == the left padding of the full-sequence conv.
        self._buf = torch.zeros(self.in_channels, 2, self.in_freq)

    def feed(self, x: torch.Tensor) -> torch.Tensor:
        """x: (C_in, T, F_in) frames. Returns (C_out, T_out, F_out)."""
        if x.shape[0] != self.in_channels or x.shape[2] != self.in_freq:
            raise ValueError(f"expected ({self.in_channels}, T, {self.in_freq}), got {tuple(x.shape)}")
        x = torch.cat([self._buf.to(x.device), x], dim=1)  # (C, T_total, F)
        total = x.shape[1]
        n_out = (total - 1) // 2
        if n_out == 0:
            self._buf = x
            c_out = self.conv.out_channels
            f_out = (self.in_freq + 2 - 3) // 2 + 1
            return torch.zeros(c_out, 0, f_out, device=x.device, dtype=x.dtype)
        # First n_out outputs consume input frames [: 2*n_out+1].
        seg = x[:, : 2 * n_out + 1, :]
        seg = F.pad(seg, (1, 1, 0, 0))  # frequency padding only
        out = F.relu(self.conv(seg.unsqueeze(0)).squeeze(0))
        # Frames from 2*n_out onward belong to the next output.
        self._buf = x[:, 2 * n_out :, :]
        return out


class ConvSubsampling(nn.Module):
    """2x2 conv subsampling with a streaming mode."""

    def __init__(self, n_mels: int, d_model: int):
        super().__init__()
        self._n_mels = n_mels
        self.d_model = d_model
        self.conv1 = nn.Conv2d(1, d_model, kernel_size=3, stride=2)
        self.conv2 = nn.Conv2d(d_model, d_model, kernel_size=3, stride=2)
        # Frequency: 80 -> 40 -> 20 (kernel 3, stride 2, pad 1 each layer).
        self.freq_out = (n_mels + 2 - 3) // 2 + 1
        self.freq_out = (self.freq_out + 2 - 3) // 2 + 1
        self.out_proj = nn.Linear(d_model * self.freq_out, d_model)

    @staticmethod
    def output_length(length: int) -> int:
        """Encoder frames produced from `length` mel frames."""
        l1 = (length - 1) // 2 + 1
        return (l1 - 1) // 2 + 1

    def forward(self, x: torch.Tensor, lengths: torch.Tensor):
        """Full-sequence forward.

        x: (B, T, n_mels). Returns (out (B, T', d_model), out_lengths).
        """
        x = x.unsqueeze(1)  # (B, 1, T, F)
        x = F.pad(x, (1, 1, 2, 0))  # left-pad time by 2 (causal), freq by 1
        x = F.relu(self.conv1(x))  # (B, d, T1, F1)
        x = F.pad(x, (1, 1, 2, 0))
        x = F.relu(self.conv2(x))  # (B, d, T', F')
        x = x.permute(0, 2, 1, 3).contiguous()  # (B, T', d, F')
        x = x.view(x.shape[0], x.shape[1], -1)
        x = self.out_proj(x)
        # Tensor arithmetic (traceable for ONNX export): L -> ceil(L/2) twice.
        l1 = (lengths - 1) // 2 + 1
        out_lengths = (l1 - 1) // 2 + 1
        return x, out_lengths

    # -- streaming -----------------------------------------------------

    def new_stream_state(self) -> dict:
        """Create fresh streaming buffers for one utterance (batch size 1)."""
        return {
            "layer1": _StreamingConv2dLayer(self.conv1, 1, self._n_mels),
            "layer2": _StreamingConv2dLayer(
                self.conv2, self.d_model, self._freq_after_layer1()
            ),
        }

    def _freq_after_layer1(self) -> int:
        return (self._n_mels + 2 - 3) // 2 + 1

    def feed(self, state: dict, frames: torch.Tensor) -> torch.Tensor:
        """Feed mel frames (T, n_mels) for one utterance. Returns (T', d)."""
        if frames.numel() == 0:
            return torch.zeros(0, self.d_model, device=frames.device, dtype=frames.dtype)
        x = frames.unsqueeze(0)  # (1, T, F)
        x = state["layer1"].feed(x)  # (d, T1, F1)
        x = state["layer2"].feed(x)  # (d, T', F')
        x = x.permute(1, 0, 2).contiguous()  # (T', d, F')
        x = x.view(x.shape[0], -1)
        return self.out_proj(x)
