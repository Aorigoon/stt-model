# Training plan — v0 proof-of-concept (Kaggle T4, 30 h/week budget)

**Date:** 2026-11-13 · **Status:** ready to launch after data-quality sign-off
**Owner:** Phase-1 coordinator · **Approval:** Zain approved Kaggle launch 2026-11-13 15:57 PKT

## 1. What v0 is (honest scope)

A proof-of-concept, not a Moonshine-beater. It validates the full pipeline
end to end: real multilingual data → from-scratch streaming transducer
training on Kaggle → checkpointed model → WER + latency measurement.
With ~45–50 h of training audio, expect demo-quality accuracy (agreed
with Zain 2026-11-13: en roughly 15–20% WER on clean test, Urdu weakest
at roughly 30–40%+, other languages in between) — production-quality it
is not. v0's deliverable is a *working trained model + measured numbers*,
which is what the next round (more data, more epochs) builds on. The
scale-up afterwards (LibriSpeech 960 h, MLS 918 h, AISHELL-1 178 h, …)
is a separate decision; ~5000 h of training would need 750–1,500 T4
GPU-hours, i.e. rented GPU or the $30-credit provider, not Kaggle free.

## 2. Data (Phase 1, final numbers after audit — see DATA_MANIFEST.md)

| Lang | Source | Utts | Hours |
|---|---|---|---|
| en | LibriSpeech train-clean-100 subset | 2,767 | 10.00 |
| zh | Common Voice zh-CN v7 (validated.tsv) | 5,931 | 9.81 |
| hi | Common Voice Urdu (FLEURS ur_pk validated + mbilalcr07 filtered, UNVALIDATED part) | ~6,000 | ~9–12 |
| es | MLS Spanish shard 0 | 2,348 | 10.00 |
| ar | Common Voice ar v7 (validated.tsv) | ~7,300 | ~9.5 |
| **Total** | | **~24,500** | **~50** |

Train/val split: stratified 2% val per language (seed 42), built by
`scripts/package_kaggle.py` at packaging time. Vocab built from train
transcripts (`scripts/build_vocab.py`, max 4096 chars).

Data-quality gate (mandatory, before launch): `scripts/audit_manifest.py`
on all 5 manifests — 0 empty transcripts, 0 duplicates, 0 duration
outliers (<0.5 s / >30 s), 0 corrupt files. Urdu unvalidated part is
silence/low-RMS filtered and labelled UNVALIDATED in the manifest.

## 3. Model & training config

- Model: streaming Conformer RNN-T, **46.75M params** (encoder 31.46M +
  5 adapters 9.90M + predictor 2.95M + joint 2.43M). Verified by
  `scripts/count_params.py`.
- Config: `configs/v0.yaml` (= `configs/base.yaml` with epochs 35).
- Optimizer: AdamW, lr 1e-3, betas (0.9, 0.98), warmup 2000 steps,
  cosine decay to 10% floor. AMP fp16, grad checkpointing on.
- Batch: micro-batch 8 × grad-accum 4 = **effective batch 32**.
- Steps/epoch ≈ 24,500 / 32 ≈ **~765 optimizer steps** (exact number
  printed by train.py at start).
- **Epochs: 35** (correction from 100 in base.yaml — 100 epochs would be
  ~45–90 T4 hours, outside the 30 h/week budget, and risks overfitting on
  ~50 h of data). Total ≈ **~26,800 optimizer steps**.
- Checkpoints: `last.pt` every 2000 steps, `best.pt` on val-WER
  improvement, `final.pt` at end. Each ~600 MB (model + AdamW + scheduler).
  Writes are atomic (temp file + rename) and the last two numbered
  checkpoints are kept as backup (`ckpt-<step>.pt`) — see §5.
- Val WER (greedy, 200 utts) every 5000 steps + at end.

## 4. Kaggle sessions (12 h max per session)

| Session | Kernel | Starts from | Ends at | Cap |
|---|---|---|---|---|
| 1 | `stt-v0-train-s1` | scratch | ~12 h limit or done | no max-steps; resume-safe checkpoints |
| 2 | `stt-v0-train-s2` | s1 `last.pt` (via kernel_sources) | ~12 h limit or done | same |
| 3 (if needed) | `stt-v0-train-s3` | s2 `last.pt` | 35 epochs done | same |

- Dataset: `zainislamicstudio/stt-v0` (code + processed data + manifests
  with Kaggle paths + vocab). Uploaded once via `kaggle datasets create`.
- Resume: each session's kernel attaches the previous session's kernel
  output as a data source (`kernel_sources` in kernel-metadata.json);
  checkpoints land in `/kaggle/input/<prev-kernel>/`. Fallback: numbered
  `ckpt-<step>.pt`, then `best.pt`. A local backup copy of `best.pt` is
  downloaded after each session when feasible.
- Throughput is unknown before session 1 (see §6). If the projection
  exceeds the budget, cut epochs on resume (`--epochs` override works
  with `--resume`) — do not exceed the quota.

## 5. Checkpoint safety (why resume is safe)

- `save_checkpoint` writes to a temp file then `os.replace` (atomic on
  POSIX): a 12 h timeout kill can never leave a half-written `last.pt`.
- Every save also writes `ckpt-<step>.pt`; only the two most recent
  numbered checkpoints are kept (older ones deleted). If `last.pt` is
  ever unreadable, resume from the newest `ckpt-<step>.pt`.
- Output dir per session: `/kaggle/working/runs/v0-s<N>/`. Kaggle saves
  the working dir as kernel output even on timeout.

## 6. First-hour throughput protocol (session 1)

Within the first hour of session 1, read `train_log.jsonl` from the
running kernel (or its log output) and record:
- steps/sec (optimizer steps) and micro-batches/sec,
- minutes/epoch = steps-per-epoch / steps-per-sec / 60,
- projected total hours for 35 epochs,
- projected quota usage (cumulative GPU hours vs 30 h/week).

Decision point: if projected total > 28 h, reduce epochs (e.g. to 25–30)
via `--epochs` on the next resume and record the change here + in the
final report. Update this file with the measured numbers.

Measured throughput (fill in after session 1, hour 1):
- steps/sec: _TBD_ · min/epoch: _TBD_ · projected total: _TBD_ h
- Quota used after session 1: _TBD_ h / 30 h

## 7. Quota discipline

- Free Kaggle GPU quota: **30 h/week**. Track cumulative session
  runtimes (Kaggle shows per-notebook runtime; add them up).
- Stop launching new sessions once projected cumulative use reaches
  ~28 h. Save the latest checkpoint, download `best.pt` if feasible,
  and report.
- Modal is a fallback but is NOT connected — do not launch anything on
  Modal; tell the parent agent first.

## 8. After training (v0 evaluation)

1. Download `best.pt` + `train_log.jsonl` + `vocab.json`.
2. `scripts/evaluate.py` on the held-out val manifests: overall +
   per-language WER (zh as CER).
3. Latency: Moonshine-definition model-only latency + ONNX export
   (`scripts/export_onnx.py`) and onnxruntime check.
4. Record everything in `SMOKE_TEST.md` (extend) or a new
   `TRAINING_V0_RESULTS.md`, and in the final report to the parent agent.

## 9. Risks (honest)

- Throughput unknown until session 1 runs; the 35-epoch estimate
  (~15–30 h) is a guess until measured.
- ~50 h of data is small for 5 languages; v0 accuracy will be
  demo-quality (en ~15–20% WER, Urdu ~30–40%+). This is expected and is
  not a failure of the pipeline.
- No real code-switched training data yet (synthetic splicing is planned,
  not built) — code-switching performance will be poor in v0.
- Kaggle session/output quirks (12 h limit, output persistence) are
  handled by §5, but a first-time launch can still surprise.
