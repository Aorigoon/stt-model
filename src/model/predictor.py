"""RNN-T prediction network: token embedding + stacked LSTM.

The predictor is autoregressive over emitted tokens only (no audio). It
is initialised by feeding the blank token as SOS; during decoding each
emitted token is fed back one step at a time, carrying the LSTM state.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PredictionNetwork(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, hidden: int, n_layers: int, dropout: float = 0.0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.lstm = nn.LSTM(
            d_model, hidden, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0
        )
        self.hidden = hidden
        self.n_layers = n_layers

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids: (B, U) already SOS-prefixed. Returns (B, U, hidden)."""
        emb = self.embedding(token_ids)
        out, _ = self.lstm(emb)
        return out

    def init_state(self, batch: int, device: torch.device):
        h = torch.zeros(self.n_layers, batch, self.hidden, device=device)
        c = torch.zeros(self.n_layers, batch, self.hidden, device=device)
        return (h, c)

    def step(self, token: torch.Tensor, state):
        """One autoregressive step. token: (B,) long. Returns (hidden (B, hidden), new_state)."""
        emb = self.embedding(token).unsqueeze(1)  # (B, 1, d)
        out, new_state = self.lstm(emb, state)
        return out.squeeze(1), new_state
