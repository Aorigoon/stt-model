"""RNN-T joint network: combines encoder frames and predictor states.

    logits[t, u] = Out(tanh(EncProj(enc[t]) + PredProj(pred[u])))

The full forward produces (B, T, U+1, V) logits in fp32 for the loss.
``forward_step`` scores a single (frame, predictor state) pair during
greedy decoding.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointNetwork(nn.Module):
    def __init__(self, d_enc: int, d_pred: int, joint_dim: int, vocab_size: int):
        super().__init__()
        self.enc_proj = nn.Linear(d_enc, joint_dim)
        self.pred_proj = nn.Linear(d_pred, joint_dim)
        self.out = nn.Linear(joint_dim, vocab_size)

    def forward(self, enc: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
        """enc: (B, T, d_enc), pred: (B, U, d_pred). Returns (B, T, U, V) fp32."""
        enc_h = self.enc_proj(enc.float())  # (B, T, J)
        pred_h = self.pred_proj(pred.float())  # (B, U, J)
        h = torch.tanh(enc_h[:, :, None, :] + pred_h[:, None, :, :])
        return self.out(h)

    def forward_step(self, enc_frame: torch.Tensor, pred_hidden: torch.Tensor) -> torch.Tensor:
        """enc_frame: (B, d_enc), pred_hidden: (B, d_pred). Returns (B, V)."""
        h = torch.tanh(self.enc_proj(enc_frame.float()) + self.pred_proj(pred_hidden.float()))
        return self.out(h)
