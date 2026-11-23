"""Shared Conformer encoder + per-language adapters.

One encoder is shared by all 5 languages. After every Conformer layer, a
small bottleneck adapter for the utterance's language is applied:

    x = x + Up(GELU(Down(LayerNorm(x))))

The up-projection is initialised near zero, so a fresh adapter is close
to the identity and training starts from the shared representation.
Adapters are small (~2M params per language at bottleneck 256) and only
the active language's adapter runs at inference time, so the per-language
cost at runtime is one adapter, not five.

Training batches may mix languages: the forward pass routes each row to
its language's adapter. Streaming is single-utterance, so it takes one
language id.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint

from .conformer import ConformerLayer, build_causal_mask, new_layer_cache
from .subsampling import ConvSubsampling


class LanguageAdapter(nn.Module):
    def __init__(self, d_model: int, bottleneck: int):
        super().__init__()
        self.ln = nn.LayerNorm(d_model)
        self.down = nn.Linear(d_model, bottleneck)
        self.up = nn.Linear(bottleneck, d_model)
        # Near-zero init: adapter starts as (almost) the identity.
        nn.init.normal_(self.up.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = self.down(h)
        h = nn.functional.gelu(h)
        h = self.up(h)
        return x + h


class ConformerEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m = cfg.model
        fe = cfg.frontend
        self.d_model = m.d_model
        self.languages = list(m.languages)
        self.lang_to_id = {lang: i for i, lang in enumerate(self.languages)}
        self.left_context_frames = m.left_context_frames
        self.grad_checkpointing = False

        self.subsample = ConvSubsampling(fe.n_mels, m.d_model)
        self.layers = nn.ModuleList(
            [
                ConformerLayer(m.d_model, m.n_heads, m.ff_dim, m.conv_kernel, m.dropout)
                for _ in range(m.n_layers)
            ]
        )
        self.adapters = nn.ModuleDict(
            {
                lang: nn.ModuleList(
                    [
                        LanguageAdapter(m.d_model, m.adapter_bottleneck)
                        for _ in range(m.n_layers)
                    ]
                )
                for lang in self.languages
            }
        )
        self.final_ln = nn.LayerNorm(m.d_model)

    # -- full sequence (training / offline eval) ------------------------

    def _apply_adapters(self, x: torch.Tensor, lang_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """Route each batch row through its language's adapter for this layer."""
        # No `rows.any()` guard here on purpose: it is data-dependent Python
        # control flow, so ONNX tracing baked in only the traced language's
        # adapter. Every row matches exactly one language, so the where-chain
        # applies each row's adapter exactly once, and the trace keeps all 5.
        for lang, lid in self.lang_to_id.items():
            rows = lang_ids == lid
            x = torch.where(
                rows[:, None, None],
                self.adapters[lang][layer_idx](x),
                x,
            )
        return x

    def forward(
        self,
        mel: torch.Tensor,
        mel_lengths: torch.Tensor,
        lang_ids: torch.Tensor,
    ):
        """mel: (B, T, n_mels). Returns (enc (B, T', d), out_lengths)."""
        x, lengths = self.subsample(mel, mel_lengths)
        attn_mask = build_causal_mask(lengths, x.shape[1], x.device)
        for i, layer in enumerate(self.layers):
            if self.grad_checkpointing and self.training:
                x = checkpoint.checkpoint(layer, x, attn_mask, use_reentrant=False)
            else:
                x = layer(x, attn_mask)
            x = self._apply_adapters(x, lang_ids, i)
        return self.final_ln(x), lengths

    # -- streaming --------------------------------------------------------

    def new_stream_state(self) -> dict:
        return {
            "subsample": self.subsample.new_stream_state(),
            "layers": [new_layer_cache() for _ in self.layers],
        }

    def forward_chunk(
        self,
        frames: torch.Tensor,
        state: dict,
        lang_id: int,
    ) -> torch.Tensor:
        """Encode one chunk of mel frames for a single utterance.

        frames: (T, n_mels). Returns encoder frames (T', d); may be empty
        (T' == 0) if the chunk produced no complete subsampled frame.
        """
        x = self.subsample.feed(state["subsample"], frames)
        if x.shape[0] == 0:
            return x
        x = x.unsqueeze(0)  # (1, T', d)
        lang = self.languages[lang_id]
        for i, layer in enumerate(self.layers):
            x = layer.forward_chunk(x, state["layers"][i], self.left_context_frames)
            x = self.adapters[lang][i](x)
        x = self.final_ln(x)
        return x.squeeze(0)
