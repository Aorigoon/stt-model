#!/usr/bin/env python3
"""Correctness tests for the streaming pipeline. No pytest needed:

    python tests/test_streaming.py

Checks:
  1. Tokenizer round-trip for all 5 scripts.
  2. Streaming log-Mel == offline log-Mel.
  3. Chunked encoder == full-sequence encoder (streaming equivalence).
  4. Pure-PyTorch RNNT loss == torchaudio RNNT loss.
  5. Streaming decoder emits words with timestamps (mechanics only).
  6. One training step runs and the loss is finite.
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data import read_manifest  # noqa: F401  (import check)
from src.decoding import StreamingDecoder
from src.frontend import MelFrontend, StreamingMelFrontend
from src.model.transducer import StreamingTransducer
from src.rnnt_loss import rnnt_loss
from src.tokenizer import CharTokenizer, build_vocab

ROOT = Path(__file__).resolve().parents[1]
PASS = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name} {detail}")
    PASS.append(ok)
    if not ok:
        raise AssertionError(f"{name} FAILED: {detail}")


def test_tokenizer():
    texts = [
        "hello world 123",
        "你好世界",
        "नमस्ते दुनिया",
        "السلام علیکم",
        "hola mundo",
        "مرحبا بالعالم",
    ]
    tok = build_vocab(texts, max_vocab=512)
    for t in texts:
        ids = tok.encode(t)
        assert tok.decode(ids) == t.lower(), (t, tok.decode(ids))
    check("tokenizer round-trip (5 scripts)", True, f"vocab={tok.vocab_size}")


def test_streaming_mel():
    cfg = load_config(ROOT / "configs" / "tiny.yaml")
    torch.manual_seed(0)
    wav = torch.randn(16000 * 2)  # 2 s
    offline = MelFrontend(cfg)(wav)
    stream = StreamingMelFrontend(cfg)
    frames = []
    # Ragged chunk sizes on purpose.
    pos = 0
    # Chunk sizes sum to 32000 (the whole 2 s wav).
    for size in [1280, 3000, 500, 1280, 2000, 4000, 1280, 18660]:
        chunk = wav[pos : pos + size]
        pos += size
        frames.append(stream.feed(chunk))
    streamed = torch.cat(frames, dim=0)
    # feed() frames must equal the offline frames exactly.
    n = min(streamed.shape[0], offline.shape[0])
    diff = (streamed[:n] - offline[:n]).abs().max().item()
    check("streaming mel == offline mel", diff < 1e-4 and streamed.shape[0] == offline.shape[0],
          f"frames={streamed.shape[0]}, max diff={diff:.2e}")


def test_streaming_encoder():
    cfg = load_config(ROOT / "configs" / "tiny.yaml")
    torch.manual_seed(0)
    tok = build_vocab(["hello world 你好世界 नमस्ते hola مرحبا"], max_vocab=512)
    model = StreamingTransducer(cfg, tok.vocab_size)
    model.eval()
    mel = torch.randn(40, cfg.frontend.n_mels)  # 0.4 s
    with torch.no_grad():
        full, lengths = model.encoder(
            mel.unsqueeze(0), torch.tensor([40]), torch.tensor([0])
        )
        state = model.encoder.new_stream_state()
        outs = []
        for i in range(0, 40, 8):
            outs.append(model.encoder.forward_chunk(mel[i : i + 8], state, 0))
        chunked = torch.cat(outs, dim=0)
    diff = (full[0, : int(lengths[0])] - chunked).abs().max().item()
    check("chunked encoder == full encoder", diff < 1e-5 and chunked.shape[0] == int(lengths[0]),
          f"frames={chunked.shape[0]}, max diff={diff:.2e}")


def test_rnnt_loss_backends():
    torch.manual_seed(0)
    B, T, U, V = 2, 6, 3, 7
    logits = torch.randn(B, T, U + 1, V, requires_grad=True)
    targets = torch.randint(1, V, (B, U))
    logit_lengths = torch.tensor([6, 5])
    target_lengths = torch.tensor([3, 2])
    l_ta = rnnt_loss(logits, targets, logit_lengths, target_lengths, backend="torchaudio")
    l_pt = rnnt_loss(logits, targets, logit_lengths, target_lengths, backend="pytorch")
    diff = abs(l_ta.item() - l_pt.item())
    check("rnnt loss: torchaudio == pytorch fallback", diff < 1e-3,
          f"ta={l_ta.item():.4f} pt={l_pt.item():.4f} diff={diff:.2e}")
    # Gradient flows through the fallback.
    l_pt.backward()
    check("rnnt loss fallback: grad flows", logits.grad is not None and torch.isfinite(logits.grad).all().item())


def test_streaming_decoder():
    cfg = load_config(ROOT / "configs" / "tiny.yaml")
    torch.manual_seed(0)
    tok = build_vocab(["hello world 你好世界 नमस्ते hola مرحبا"], max_vocab=512)
    model = StreamingTransducer(cfg, tok.vocab_size)
    model.eval()
    dec = StreamingDecoder(model, tok, cfg, "cpu", "en")
    wav = torch.sin(2 * torch.pi * 220 * torch.arange(16000) / 16000)
    partials = 0
    for i in range(0, 16000, 1280):
        res = dec.feed_pcm(wav[i : i + 1280])
        assert isinstance(res["text"], str)
        partials += 1
    final = dec.finalize()
    words = final["words"]
    ok = True
    prev_end = -1.0
    for w in words:
        if not (0.0 <= w["start"] <= w["end"] and w["start"] >= prev_end - 1e-9):
            ok = False
        prev_end = w["end"]
    check("streaming decoder emits timestamped words", ok and final["is_final"],
          f"partials={partials} words={len(words)} text={final['text'][:40]!r}")


def test_training_step():
    cfg = load_config(ROOT / "configs" / "tiny.yaml")
    torch.manual_seed(0)
    tok = build_vocab(["hello world", "你好世界", "hola mundo"], max_vocab=512)
    model = StreamingTransducer(cfg, tok.vocab_size)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    mel = torch.randn(2, 50, cfg.frontend.n_mels)
    # Build a small batch by hand.
    t1 = tok.encode("hello world")
    t2 = tok.encode("hola mundo")
    max_u = max(len(t1), len(t2))
    tg = torch.full((2, max_u), tok.pad_id, dtype=torch.long)
    tg[0, : len(t1)] = torch.tensor(t1)
    tg[1, : len(t2)] = torch.tensor(t2)
    logits, enc_lens, _ = model(
        mel, torch.tensor([50, 40]), tg, torch.tensor([len(t1), len(t2)]), torch.tensor([0, 3])
    )
    loss = rnnt_loss(logits, tg, enc_lens, torch.tensor([len(t1), len(t2)]))
    assert torch.isfinite(loss), f"loss not finite: {loss.item()}"
    loss.backward()
    opt.step()
    check("training step runs, loss finite", True, f"loss={loss.item():.4f}")


def main():
    t0 = time.time()
    test_tokenizer()
    test_streaming_mel()
    test_streaming_encoder()
    test_rnnt_loss_backends()
    test_streaming_decoder()
    test_training_step()
    print(f"\nALL {len(PASS)} TESTS PASSED in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
