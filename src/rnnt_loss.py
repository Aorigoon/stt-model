"""RNN-T loss.

Primary backend: ``torchaudio.functional.rnnt_loss`` (fast C++/CUDA).
Fallback: a pure-PyTorch forward-backward implementation (``_rnnt_loss_pytorch``),
used only if torchaudio's loss is unavailable. The fallback is O(T*U)
sequential steps per utterance -- correct but slow; it exists so training
never hard-depends on one extension. The two backends are numerically
compared in tests/test_streaming.py.
"""

from __future__ import annotations

import torch

try:
    from torchaudio.functional import rnnt_loss as _ta_rnnt_loss

    _HAS_TORCHAUDIO_LOSS = True
except Exception:  # pragma: no cover - torchaudio missing or broken
    _ta_rnnt_loss = None
    _HAS_TORCHAUDIO_LOSS = False


def _rnnt_loss_single(log_probs, target, blank: int = 0) -> torch.Tensor:
    """Forward-backward loss for one utterance.

    log_probs: (T, U+1, V) log-softmaxed logits. target: (U,) token ids.
    Returns -log P(target | audio) as a scalar tensor (differentiable).
    """
    T, U_plus_1, _ = log_probs.shape
    U = U_plus_1 - 1
    neg = torch.tensor(-1e30, device=log_probs.device, dtype=log_probs.dtype)
    # A[t, u]: log-prob of emitting the first u labels within the first t
    # frames. Shape (T+1, U+1). See module docstring / Graves 2012.
    A = torch.full((T + 1, U + 1), neg.item(), device=log_probs.device, dtype=log_probs.dtype)
    A[0, 0] = 0.0
    # First row: labels emitted at frame 0 before any blank.
    for u in range(1, U + 1):
        A[0, u] = A[0, u - 1] + log_probs[0, u - 1, target[u - 1]]
    for t in range(1, T + 1):
        # u = 0: blanks only.
        A[t, 0] = A[t - 1, 0] + log_probs[t - 1, 0, blank]
        for u in range(1, U + 1):
            blank_term = A[t - 1, u] + log_probs[t - 1, u, blank]
            if t < T:
                # Label emitted at frame t (the current, not-yet-blanked frame).
                label_term = A[t, u - 1] + log_probs[t, u - 1, target[u - 1]]
                A[t, u] = torch.logsumexp(torch.stack([blank_term, label_term]), dim=0)
            else:
                # No frame T exists: only the blank transition is possible.
                A[t, u] = blank_term
    return -A[T, U]


def _rnnt_loss_pytorch(logits, targets, logit_lengths, target_lengths, blank: int = 0) -> torch.Tensor:
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    losses = []
    for b in range(logits.shape[0]):
        t_len = int(logit_lengths[b])
        u_len = int(target_lengths[b])
        lp = log_probs[b, :t_len, : u_len + 1, :]
        losses.append(_rnnt_loss_single(lp, targets[b, :u_len], blank=blank))
    return torch.stack(losses).mean()


def rnnt_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    logit_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = 0,
    backend: str = "auto",
) -> torch.Tensor:
    """Mean RNN-T loss over the batch.

    logits: (B, T, U+1, V) float. targets: (B, U) long.
    backend: "auto" (torchaudio if available, else PyTorch), "torchaudio",
    or "pytorch".
    """
    use_ta = backend == "torchaudio" or (backend == "auto" and _HAS_TORCHAUDIO_LOSS)
    if use_ta:
        if not _HAS_TORCHAUDIO_LOSS:
            raise RuntimeError("torchaudio rnnt_loss requested but not available")
        # torchaudio's C++ op requires int32 targets/lengths.
        return _ta_rnnt_loss(
            logits.float().contiguous(),
            targets.to(torch.int32),
            logit_lengths.to(torch.int32),
            target_lengths.to(torch.int32),
            blank=blank,
        )
    return _rnnt_loss_pytorch(logits, targets, logit_lengths, target_lengths, blank=blank)
