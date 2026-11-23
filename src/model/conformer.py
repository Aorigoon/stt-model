"""Conformer layer (Macaron FFN + MHSA + convolution), causal and streaming.

Design notes (deviations from the original Conformer, all deliberate):
- No positional encoding. The convolution module gives the model local
  order information, and absolute positions break streaming (a frame's
  encoding would change as more audio arrives). Standard practice for
  streaming conformers.
- LayerNorm (not BatchNorm) in the convolution module: BatchNorm's batch
  statistics do not exist for a single streaming chunk.
- Attention is always causal, in training and in inference, so the model
  never learns to use future context that streaming cannot provide.
  Training uses a full causal mask; streaming uses a KV cache truncated
  to `left_context_frames` past frames (the only train/serve difference,
  and only for audio longer than the left context).

Each layer supports two modes:
- ``forward(x, attn_mask)``: full sequence (training / offline eval).
- ``forward_chunk(x, cache, left_context)``: one chunk, batch size 1,
  with a cache dict ``{"k", "v", "conv"}`` that is updated in place.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForward(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, dropout: float):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, ff_dim)
        self.linear2 = nn.Linear(ff_dim, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = F.silu(self.linear1(h))
        h = self.dropout(h)
        h = self.linear2(h)
        return self.dropout(h)


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln = nn.LayerNorm(d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, d) -> (B, H, T, d_head)
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.d_head).transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        # (B, H, T, d_head) -> (B, T, d)
        b, _, t, _ = x.shape
        return x.transpose(1, 2).contiguous().view(b, t, self.d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        """Full-sequence causal attention. attn_mask: (B, 1, T, T) additive."""
        h = self.ln(x)
        q = self._split(self.q_proj(h))
        k = self._split(self.k_proj(h))
        v = self._split(self.v_proj(h))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout.p if self.training else 0.0
        )
        return self.dropout(self.out_proj(self._merge(out)))

    def forward_chunk(
        self,
        x: torch.Tensor,
        cache: dict,
        left_context: int,
    ) -> torch.Tensor:
        """Chunk attention with a KV cache. x: (1, T_chunk, d)."""
        h = self.ln(x)
        q = self._split(self.q_proj(h))
        k_new = self._split(self.k_proj(h))
        v_new = self._split(self.v_proj(h))
        if cache.get("k") is not None:
            k = torch.cat([cache["k"], k_new], dim=2)
            v = torch.cat([cache["v"], v_new], dim=2)
        else:
            k, v = k_new, v_new
        # Truncate to the most recent `left_context` frames.
        if left_context is not None and k.shape[2] > left_context:
            k = k[:, :, -left_context:, :]
            v = v[:, :, -left_context:, :]
        cache["k"], cache["v"] = k, v
        total = k.shape[2]
        chunk = q.shape[2]
        # Causal within the chunk; all cached (past) frames are visible.
        mask = torch.zeros(1, 1, chunk, total, device=x.device, dtype=x.dtype)
        if chunk > 1:
            causal = torch.triu(
                torch.ones(chunk, chunk, device=x.device, dtype=torch.bool), diagonal=1
            )
            mask[:, :, :, total - chunk :] = torch.where(
                causal, torch.tensor(-1e9, dtype=x.dtype, device=x.device), torch.tensor(0.0, dtype=x.dtype, device=x.device)
            )
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.dropout(self.out_proj(self._merge(out)))


class ConvolutionModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int, dropout: float):
        super().__init__()
        self.kernel_size = kernel_size
        self.ln = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.depthwise = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, groups=d_model
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def _pointwise_glu(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, d) -> (B, d, T) after GLU
        h = self.pointwise1(x.transpose(1, 2))  # (B, 2d, T)
        h1, h2 = h.chunk(2, dim=1)
        return h1 * torch.sigmoid(h2)  # GLU, (B, d, T)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = self._pointwise_glu(h)  # (B, d, T)
        h = F.pad(h, (self.kernel_size - 1, 0))  # causal left padding
        h = self.depthwise(h)  # (B, d, T)
        h = h.transpose(1, 2)  # (B, T, d)
        h = self.ln2(h)
        h = F.silu(h)
        h = self.pointwise2(h.transpose(1, 2)).transpose(1, 2)
        return self.dropout(h)

    def forward_chunk(self, x: torch.Tensor, cache: dict) -> torch.Tensor:
        h = self.ln(x)
        h = self._pointwise_glu(h)  # (1, d, T_chunk)
        k = self.kernel_size
        if cache.get("conv") is not None:
            h_full = torch.cat([cache["conv"], h], dim=2)
        else:
            h_full = F.pad(h, (k - 1, 0))
        # Depthwise conv over the full window; output length == chunk length.
        out = self.depthwise(h_full)
        cache["conv"] = h_full[:, :, -(k - 1) :] if k > 1 else h_full[:, :, :0]
        out = out.transpose(1, 2)
        out = self.ln2(out)
        out = F.silu(out)
        out = self.pointwise2(out.transpose(1, 2)).transpose(1, 2)
        return self.dropout(out)


class ConformerLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_dim: int, conv_kernel: int, dropout: float):
        super().__init__()
        self.ffn1 = FeedForward(d_model, ff_dim, dropout)
        self.self_attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.conv = ConvolutionModule(d_model, conv_kernel, dropout)
        self.ffn2 = FeedForward(d_model, ff_dim, dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.self_attn(x, attn_mask)
        x = x + self.conv(x)
        x = x + 0.5 * self.ffn2(x)
        return x

    def forward_chunk(self, x: torch.Tensor, cache: dict, left_context: int) -> torch.Tensor:
        x = x + 0.5 * self.ffn1(x)
        x = x + self.self_attn.forward_chunk(x, cache, left_context)
        x = x + self.conv.forward_chunk(x, cache)
        x = x + 0.5 * self.ffn2(x)
        return x


def build_causal_mask(lengths: torch.Tensor, max_len: int, device: torch.device) -> torch.Tensor:
    """Additive attention mask (B, 1, T, T): causal + key padding.

    Position (i, j) is masked (-1e9) when j > i (future) or when key j is
    past the sequence length. Query positions past the length are left
    unmasked (their outputs are ignored downstream).
    """
    idx = torch.arange(max_len, device=device)
    causal = idx[None, :] > idx[:, None]  # (T, T): True where j > i
    key_pad = idx[None, None, :] >= lengths[:, None, None]  # (B, 1, T)
    mask = causal[None, None, :, :] | key_pad[:, :, None, :]
    return torch.where(
        mask,
        torch.tensor(-1e9, device=device),
        torch.tensor(0.0, device=device),
    )


def new_layer_cache() -> dict:
    return {"k": None, "v": None, "conv": None}
