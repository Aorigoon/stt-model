"""Streaming RNN-T transducer: encoder + predictor + joint.

Full-sequence ``forward`` is used for training (and offline eval);
streaming inference goes through the encoder's chunk API plus the
predictor/joint step APIs, orchestrated by src/decoding.py.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .encoder import ConformerEncoder
from .joint import JointNetwork
from .predictor import PredictionNetwork


class StreamingTransducer(nn.Module):
    def __init__(self, cfg, vocab_size: int):
        super().__init__()
        self.cfg = cfg
        m = cfg.model
        self.vocab_size = vocab_size
        self.encoder = ConformerEncoder(cfg)
        self.predictor = PredictionNetwork(
            vocab_size, m.d_model, m.predictor_hidden, m.predictor_layers, dropout=m.dropout
        )
        self.joint = JointNetwork(m.d_model, m.predictor_hidden, m.joint_dim, vocab_size)

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        targets: torch.Tensor,
        target_lengths: torch.Tensor,
        lang_ids: torch.Tensor,
    ):
        """Training forward.

        mel: (B, T, n_mels); targets: (B, U) token ids (no SOS).
        Returns (logits (B, T', U+1, V) fp32, enc_lengths, target_lengths).
        """
        enc, enc_lengths = self.encoder(mel, mel_lengths, lang_ids)
        # SOS-prefix the targets with the blank token (id 0).
        sos = torch.zeros(targets.shape[0], 1, dtype=torch.long, device=targets.device)
        pred_in = torch.cat([sos, targets], dim=1)  # (B, U+1)
        pred = self.predictor(pred_in)  # (B, U+1, hidden)
        logits = self.joint(enc, pred)
        return logits, enc_lengths, target_lengths

    def count_parameters(self) -> dict:
        def _count(mod: nn.Module) -> int:
            return sum(p.numel() for p in mod.parameters())

        breakdown = {
            "encoder_shared": _count(self.encoder.subsample)
            + _count(self.encoder.layers)
            + _count(self.encoder.final_ln),
            "adapters": _count(self.encoder.adapters),
            "predictor": _count(self.predictor),
            "joint": _count(self.joint),
        }
        breakdown["total"] = sum(breakdown.values())
        per_lang = _count(self.encoder.adapters) // max(1, len(self.encoder.languages))
        breakdown["adapters_per_language"] = per_lang
        return breakdown


class PredictorJointStep(nn.Module):
    """One greedy-decoding step, as a standalone module for ONNX export.

    forward(enc_frame (1, d), token (1,), h, c) -> (logits (1, V), h2, c2).
    The token fed in is the previously emitted token (blank for SOS).
    """

    def __init__(self, model: StreamingTransducer):
        super().__init__()
        self.predictor = model.predictor
        self.joint = model.joint

    def forward(self, enc_frame, token, h, c):
        pred_hidden, (h2, c2) = self.predictor.step(token, (h, c))
        logits = self.joint.forward_step(enc_frame, pred_hidden)
        return logits, h2, c2
