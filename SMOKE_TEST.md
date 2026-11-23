# Smoke test — Phase 1 model scaffold

**Date:** 2026-11-13
**Environment:** VM, 4 CPUs, ~8 GB RAM, torch 2.15.0+cpu, torchaudio 2.11.1+cpu,
Python 3.12. No packages installed by this track (shared venv as provided).
**Verdict: PASS** — the full pipeline runs end-to-end on CPU, loss decreases,
streaming emits timestamped words. Two exceptions, recorded honestly below:
WER is meaningless on synthetic noise audio (expected), and ONNX export could
not be verified because the `onnx` package is missing from the venv.

## 1. Correctness tests — 7/7 PASS

`python tests/test_streaming.py` (4.2 s):

| Test | Result |
|---|---|
| Tokenizer round-trip (en, zh, hi-Devanagari, hi-Urdu, es, ar) | PASS (vocab 43) |
| Streaming log-Mel == offline log-Mel | PASS (198 frames, max diff 4.77e-07) |
| Chunked encoder == full-sequence encoder | PASS (10 frames, max diff 1.43e-06) |
| RNNT loss: torchaudio == pure-PyTorch fallback | PASS (13.7246 vs 13.7246, diff 9.54e-07) |
| RNNT fallback: gradients flow | PASS |
| Streaming decoder emits timestamped words | PASS (13 partials, 1 word) |
| Training step runs, loss finite | PASS (loss 53.81) |

Two real bugs were found and fixed by these tests (not by inspection):
- `n_fft` (512) differed from `win_length` (400), so `torch.stft` framed on
  512 samples while the streaming frontend assumed 400. Fix: `n_fft = 400`
  in both configs + an assertion in `src/frontend.py`.
- torchaudio's `rnnt_loss` requires int32 targets/lengths. Fix: the wrapper
  in `src/rnnt_loss.py` casts.

## 2. Parameter counts (exact, from `scripts/count_params.py`)

Base config (`configs/base.yaml`, vocab 4096):

| Component | Params |
|---|---|
| Shared Conformer encoder (12 layers + subsampling) | 31,463,040 |
| Language adapters (5 × 1,980,672) | 9,903,360 |
| Prediction network | 2,954,240 |
| Joint network | 2,429,952 |
| **Total** | **46,750,592 (46.75M)** |

Tiny smoke-test config (`configs/tiny.yaml`, vocab 95 from dummy data):
443,935 params (0.44M).

## 3. Dummy data

`python scripts/gen_dummy_data.py` → `smoke/dummy/`: 20 train + 10 val
utterances (4 train + 2 val per language), 0.8–2.0 s sine-sweep + noise WAVs
at 16 kHz, fake transcripts in all 5 languages (including both Hindustani
scripts under `hi`). No real data was used; `data/` was not touched.

## 4. Training runs (CPU, tiny config, batch 4)

| Run | Steps | Loss first → last | Time |
|---|---|---|---|
| `runs/smoke` | 40 (8 epochs) | 174.76 → 52.93 | 15 s |
| `runs/smoke200` | 200 (40 epochs) | 174.76 → 29.83 | 52 s |

Loss trajectory (200-step run, from `runs/smoke200/train_log.jsonl`):

| Step | 1 | 5 | 10 | 25 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|---|---|
| Loss | 174.76 | 140.01 | 71.25 | 53.83 | 53.06 | 43.69 | 33.85 | 29.83 |

Reading: the drop 174 → ~53 is the model learning the blank prior (the
expected first phase of RNN-T training); the further drop to 29.83 is below
the all-blank floor (~U·ln V ≈ 50), which proves the model is actually
learning token predictions, not just blanks. Checkpoints (`last.pt`,
`best.pt`, `final.pt`), vocab and `train_log.jsonl` are in the run dirs.

## 5. Evaluation (`runs/smoke200/final.pt`, 10 val utterances)

WER (overall **1.0357**; en 1.00, es 1.00, hi 1.00, ar 1.00, zh 1.17) —
expected: the model is barely trained and the audio is synthetic noise, so
it emits almost nothing. The WER *machinery* (greedy decode, per-language
breakdown, zh as CER) works; the number itself is meaningless here.

Latency — Moonshine's definition (VAD end-of-segment → text returned, audio
in memory, model only), tiny model on this CPU VM, n=10:

| Run | Mean | p50 | p90 | RTF mean / max |
|---|---|---|---|---|
| 1st | 18.7 ms | 4.6 ms | 67.3 ms | 0.151 / 0.304 |
| 2nd | 4.1 ms | 4.5 ms | 4.9 ms | 0.176 / 0.292 |

The first run's p90 spike (67 ms) is a single slow utterance, most likely
CPU contention/warmup on the shared VM. **Caveat: these are tiny-model
(0.44M) numbers on a VM, not 50M-model numbers on the target phone.** They
show the measurement works and the streaming path is fast; phone latency
must be re-measured after training + ONNX export.

## 6. Streaming inference demo (trained smoke checkpoint)

`en_04.wav` ("how are you today", 1.61 s), fed in 80 ms chunks: partial
hypothesis `''` → `'h'` from chunk 2 onward, final `'h'`,
words `[{'word': 'h', 'start': 0.0, 'end': 0.04}]`.
`zh_04.wav` ("明天见", 1.49 s): final `'这这一一'`,
words `[{'word': '这这一一', 'start': 0.0, 'end': 0.04}]`.
Text is garbage (barely-trained model on noise audio) — the point is the
mechanics: partials update every chunk, final text is returned, and words
carry start/end timestamps from transducer emission times.

## 7. ONNX export — VERIFIED 2026-11-13 (coordinator follow-up)

The blocker in the original note is resolved: `onnx` 1.23.2 (+ `onnxscript`)
was installed in the venv by the coordinator. Export run on the tiny smoke
checkpoint (`runs/smoke200/final.pt`, tiny config):

```
[onnx] encoder.onnx (1.4 MB), max |torch - ort| diff: {'enc': 1.07e-06, 'out_lengths': 0.0}
[onnx] joint_step.onnx (0.4 MB), max |torch - ort| diff: {'logits': 4.77e-07, ...}
```

Both graphs export and verify against onnxruntime (max diff ~1e-06).
Only benign tracer warnings (constant folding, LSTM batch-size note).
Full 46.75M export still to be verified after real training.

## Files produced by the smoke test

- `smoke/dummy/` — dummy WAVs + train/val manifests
- `runs/smoke/`, `runs/smoke200/` — checkpoints, vocabs, logs, `eval.json`
- `/tmp/stream_demo.py` — one-off streaming demo script (not part of the repo)
