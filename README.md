# Streaming Multilingual STT — from scratch

A tiny (~50M param) **streaming** speech-to-text model built from scratch:
no pretrained weights, no fine-tuning, no distillation. The model and the
weights are ours; PyTorch is only the framework.

- **5 languages:** English, Mandarin, Hindi/Urdu ("Hindustani" — one spoken
  language, one expert, two scripts), Spanish, Arabic.
- **Architecture:** shared Conformer encoder + per-language adapters +
  RNN-T prediction network + joint network.
- **Streaming:** 80 ms chunks, causal attention, partial hypotheses with
  per-word timestamps. Target: 50–80 ms partial latency.
- **Target device (later):** Infinix Note 30 phone CPU (Helio G99).
- **Training (later):** free Kaggle T4 GPU, 30 h/week budget.

## Architecture

```
PCM 16 kHz ──► log-Mel (80 bins, 25 ms win / 10 ms hop, center=False)
                    │
                    ▼
   Causal conv subsampling (2x2) ──► 40 ms frames, d=320
                    │
                    ▼
   12x Conformer layer (d=320, 4 heads, ff=1280, conv k=31)
        + per-language bottleneck adapter after each layer
                    │
                    ▼
   RNN-T joint ──► logits (T, U+1, V) ──► greedy decode
        ▲
   Predictor: embedding + 2-layer LSTM (over emitted tokens)
```

| Component | Params (base config, vocab 4096) |
|---|---|
| Shared Conformer encoder (12 layers + subsampling) | 31.46M |
| Language adapters (5 × 1.98M, bottleneck 256) | 9.90M |
| Prediction network (embedding + 2-layer LSTM) | 2.95M |
| Joint network | 2.43M |
| **Total** | **46.75M** |

Run `python scripts/count_params.py --config configs/base.yaml --vocab <vocab.json>`
for the exact count with a real vocab (it changes with vocab size).

Key design choices (all documented in the code):
- **Character-level tokenizer**, built from training transcripts. Mandarin
  is character-level (standard for Mandarin ASR); Latin/Arabic/Urdu/
  Devanagari are characters too. No BPE trainer dependency, no OOV
  failures for covered scripts. See `src/tokenizer.py`.
- **Causal everywhere.** Training uses a full causal attention mask, so the
  model never learns to use future context that streaming cannot provide.
  The only train/serve difference is the attention left-context truncation
  (128 encoder frames ≈ 5.1 s) during streaming.
- **No positional encoding** (breaks streaming) and **LayerNorm instead of
  BatchNorm** in the convolution module (no batch stats for one chunk).
- **Adapters start as identity** (near-zero up-projection init), so training
  starts from the shared representation.
- **Framing is identical in training and streaming** (center=False mel),
  so there is no train/serve skew in the frontend.

## Latency budget (80 ms chunk)

| Stage | Time |
|---|---|
| Mel window lookahead (25 ms window, 10 ms hop) | 15 ms |
| Chunk accumulation (80 ms chunk) | 80 ms |
| Encoder + greedy decode per chunk (phone CPU, target) | < 30 ms |

Partial hypotheses update every 80 ms. Final-text latency is measured the
way Moonshine defines it: **VAD end-of-segment → text returned, audio
already in memory, model only** (no mic, no screen). See `scripts/evaluate.py`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio datasets soundfile scipy pyyaml jiwer onnxruntime
# CPU-only torch is fine for the smoke test; on Kaggle use the GPU build.
```

The shared project venv already has these installed.

## Data

Training data lives in `data/` (owned by the data track). The model code
only assumes the manifest format — see **[DATA_MANIFEST.md](DATA_MANIFEST.md)**:

```json
{"path": "/abs/path/to/utt.wav", "transcript": "hello world", "lang": "en", "duration": 1.23}
```

## Quickstart (smoke test, CPU)

```bash
# 1. Synthetic dummy data (sine/noise WAVs + fake transcripts, 5 languages)
python scripts/gen_dummy_data.py

# 2. Correctness tests (streaming equivalence, loss backends, decoder)
python tests/test_streaming.py

# 3. Tiny training run (40 steps, CPU)
python scripts/train.py --config configs/tiny.yaml \
    --manifest smoke/dummy/train.jsonl --val-manifest smoke/dummy/val.jsonl \
    --output-dir runs/smoke

# 4. Evaluate (WER + Moonshine-style latency)
python scripts/evaluate.py --config configs/tiny.yaml \
    --checkpoint runs/smoke/final.pt --vocab runs/smoke/vocab.json \
    --manifest smoke/dummy/val.jsonl --output runs/smoke/eval.json

# 5. ONNX export (pipeline validation; needs a trained checkpoint for real use)
python scripts/export_onnx.py --config configs/tiny.yaml \
    --vocab runs/smoke/vocab.json --checkpoint runs/smoke/final.pt \
    --output-dir runs/smoke/onnx
```

Results of the smoke test are recorded in [SMOKE_TEST.md](SMOKE_TEST.md).

## Train on Kaggle (T4)

```bash
# 1. Build the vocab from the real training manifests
python scripts/build_vocab.py --manifest data/train.jsonl \
    --output vocab.json --max-vocab 4096

# 2. Train (base config: batch 8 x accum 4 = 32 effective, fp16, grad checkpointing)
python scripts/train.py --config configs/base.yaml \
    --manifest data/train.jsonl --val-manifest data/val.jsonl \
    --vocab vocab.json --output-dir runs/base

# 3. Resume after a session ends
python scripts/train.py --config configs/base.yaml \
    --manifest data/train.jsonl --val-manifest data/val.jsonl \
    --vocab vocab.json --output-dir runs/base --resume runs/base/last.pt
```

Checkpoints: `last.pt` (every 2000 steps), `best.pt` (best val WER),
`final.pt` (end of training), plus `train_log.jsonl` (loss/lr/WER history).
Val WER is computed by greedy decoding (overall + per language; zh is CER).

Notes for the 30 h/week budget:
- The joint logits tensor is (B, T, U+1, V) fp32 — that is why the
  per-step batch is 8 with grad accumulation. Do not raise `batch_size`
  much without watching GPU memory.
- `wer_every_steps: 5000` runs a 200-utterance greedy WER check; each check
  costs a few minutes on a T4. Lower it if sessions are short.

## Layout

```
configs/            base.yaml (50M model, Kaggle) / tiny.yaml (smoke test)
src/
  config.py         YAML loading
  tokenizer.py      character-level multilingual tokenizer + vocab build
  frontend.py       log-Mel, offline + streaming (identical framing)
  rnnt_loss.py      torchaudio RNNT loss + pure-PyTorch fallback
  data.py           manifest dataset + collate
  decoding.py       greedy decode (offline + streaming) + word timestamps
  train_utils.py    scheduler, checkpoints, WER eval
  model/
    subsampling.py  causal 2D-conv subsampling (full + streaming)
    conformer.py    Conformer layer with KV/conv caches
    encoder.py      shared encoder + per-language adapters
    predictor.py    embedding + LSTM prediction network
    joint.py        RNN-T joint network
    transducer.py   full model + ONNX step wrapper
scripts/
  build_vocab.py  gen_dummy_data.py  count_params.py
  train.py  evaluate.py  export_onnx.py
tests/test_streaming.py   correctness tests (no pytest needed)
```

## Phase-1 status

- [x] Model code: streaming Conformer transducer + 5 language adapters
- [x] Char tokenizer (Latin, Arabic/Urdu, Devanagari, Chinese)
- [x] Chunk-wise streaming inference with word timestamps
- [x] Kaggle-ready training script (AMP, grad checkpointing, resume, per-lang WER)
- [x] Eval script (WER + Moonshine-style latency)
- [x] ONNX export (encoder + joint step, verified with onnxruntime)
- [x] Smoke test on synthetic data (see SMOKE_TEST.md)
- [ ] Real training on Kaggle (needs real data + GPU session)
- [ ] Phone deployment (ONNX Runtime on Infinix Note 30, INT8)

## Known limitations / TODOs (Phase 2)

- **No CMVN yet.** The frontend is raw log-Mel. Global mean/std from the
  training set should be computed and applied (streaming-safe: fixed stats).
- **Greedy decoding only.** No beam search / label-loop optimisations yet.
- **No dynamic chunk training.** Training uses full causal attention; the
  streaming left-context truncation (5.1 s) is a small train/serve mismatch
  for very long utterances.
- **No quantisation yet.** INT8/dynamic quantisation for the phone CPU is a
  Phase-2 step after a trained checkpoint exists.
- **Vocab cap 4096** covers the most frequent Chinese characters; rare
  characters map to `<unk>`. Raise the cap if the training corpus justifies it.
