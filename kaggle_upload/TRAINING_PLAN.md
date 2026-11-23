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

Measured throughput (measured 2026-11-13 ~18:20 PKT via the benchmark
kernel `stt-v0-benchmark`, 60 steps, B=2/accum=16, fused loss — live logs
are NOT available from a running kernel via the CLI, so a short
concurrent benchmark kernel was used instead):
- steps/sec: **0.1922** (49 steps in 255 s, steps 1→50) ·
  micro-batches/sec: 3.08 (16 micro-batches per optimizer step) ·
  min/epoch: **61.2** · projected total for 35 epochs: **35.7 h**
- Loss in benchmark: 1840.63 (step 1) → 1269.15 (step 50) — falling.
  Final val WER 1.0 at 60 steps (expected: untrained).
- Quota used after session 1: _TBD at s1 end (~12 h + ~0.3 h bench +
  ~0.1 h failed versions)_ h / 30 h

DECISION (18:20 PKT): projected 35.7 h EXCEEDS the 28 h guardrail AND
the 30 h weekly quota. By the 08:00 deadline s1+s2 will reach only
~14 epochs (~14.3 h GPU). The `--epochs` reduction was NOT applied to
s2 at first (it would not change the 08:00 outcome, and the resumed
scheduler keeps the 35-epoch cosine curve loaded from checkpoint).

ZAIN'S DECISION (23:06 PKT, main chat): cap Kaggle at **27 epochs**
(19,062 steps, ~27.5 h total — fits the 30 h quota with ~2.5 h margin);
the remaining 8 epochs run on Modal L4 later so the full 35 are
reached. The Modal resume (from the 27-epoch checkpoint, epochs back
to 35) continues the SAME cosine curve to step 24,710, so the schedule
completes correctly. s2 notebook patched 23:08 PKT with `--epochs 27`
before the ~05:40 resume. Note: s2's 12 h limit ends ~17:40 Sat, at
~23.5 epochs — a session 3 (~2.5 h) will be needed to actually reach
27 on Kaggle; that is after the 08:00 report. Modal is NOT connected
yet (Zain connects it in the morning); nothing launches on Modal
tonight.

SUPERSEDED (00:17 PKT Sat, Zain): use ALL remaining ~23 h of Kaggle
quota. New cap **29 epochs** (20,474 steps, ~29.6 h training + ~0.5 h
overhead from benchmark/failed versions/startups ≈ 30.1 h — right at
the quota edge; a quota cut in s3's final hour is possible, and
checkpoints keep resume safe). s2 re-patched 00:18 PKT to
`--epochs 29`; s3 notebook prepared (`kaggle/s3/`, kernel_sources s2
ONLY, `--epochs 29`, output v0-s3). Sessions run back-to-back: s1 ends
~05:39 → s2 immediately → s3 when s2 ends (~17:40) → until 29 epochs
or quota exhaustion (~23:00 Sat). Do NOT stop at 05:00. If quota runs
out first: download best.pt + report; Zain may provide a second Kaggle
account afterwards — do NOT create or use any other account. Modal now
covers only the remaining ~6 epochs (after Zain connects it in the
morning); nothing on Modal tonight. The 08:00 report is INTERIM — the
task continues until 29 epochs or quota out.

ACCOUNT-2 PLAN (00:27 PKT Sat, Zain): he pastes a second Kaggle
account's kaggle.json in the morning (fresh 30 h quota). When account
1's quota exhausts, training shifts to account 2 and CONTINUES from
the latest checkpoint — no restart. Do not switch until quota actually
exhausts; do not use account 2 until Zain provides its JSON. The 08:00
report must record exact checkpoint state (files, steps, epochs,
locations). Local backup rule: after each session ends, download its
best.pt + last.pt to `~/workspace/stt-project/checkpoints/` — the
local .pt is the account-2 handoff artifact (cross-account
kernel_sources do not work; it gets re-uploaded as a dataset under
account 2).

QUOTA RESET (09:06 PKT Sat, Zain): weekly quota RESET — 27 h available
on account 1. Full 35 epochs now fit here (~21 epochs left ≈ 21.4 h <
27 h). PLAN: s2 keeps its --epochs 29 cap (it will end by its 12 h
timeout at ~23 epochs, ~18:11); s3 resumes with --epochs 35 for the
final ~6 epochs. Modal + second account are NO LONGER needed for v0 —
fallback only if quota blocks s3. s3 notebook patched 09:07 PKT to
--epochs 35 (dataset source stt-v0-ckpt-s2 to be added at the
handover). PLANNING NOTE: s3's 12 h limit likely ends it ~150–250
steps short of 35 epochs (~34.7 ep); a short s4 session (~20–30 min)
may be needed to finish. Total remaining GPU ≈ 24.5 h < 27 h.

DECISION (23:06 PKT, Zain, main chat): **27 epochs cap on Kaggle +
remainder on Modal.** Kaggle runs to 27 epochs (~27.5 h total, inside
the 30 h quota); the remaining 8 epochs run on Modal L4 later to reach
the full 35. s2 resume MUST use the `--epochs 27` override (before the
~05:40 resume). Modal is NOT connected yet — Zain connects it in the
morning; nothing runs on Modal tonight.

UPDATE (00:17 PKT 2026-11-14, Zain, STT chat): use ALL remaining ~23 h
of quota — the 27-epoch cap is superseded. New cap: 29 epochs (~29.6 h
total, inside 30 h). s2 resume with --epochs 29; sessions back-to-back
(s3 if needed) until quota exhausted or 29 epochs reached. Do NOT stop
at ~05:40 when s1 ends — resume s2 immediately. If quota runs out
first, save best.pt and report; Zain may give a second Kaggle account
afterwards (do not create/use another account without his say-so).
Modal then covers only the remaining ~6 epochs.

Second account (00:27 PKT 2026-11-14, Zain): he will paste a second
Kaggle account's kaggle.json in the morning (free tier, fresh 30 h).
When account 1 quota exhausts, switch to account 2 and continue from
the latest checkpoint — no restart. Details (dataset visibility /
re-upload, kernel under account 2) to be worked out at switch time;
the 8 AM report must record checkpoint state for the handoff.

QUOTA RESET (09:06 PKT 2026-11-14, Zain): Kaggle weekly quota reset —
27 h available on account 1. Full 35 epochs now fit on this account
(~21 epochs left ≈ 21.4 h < 27 h). s2 keeps its --epochs 29 cap; s3
resumes with --epochs 35 for the final ~6 epochs. Modal + second
account no longer needed for v0 (fallback only if quota blocks s3).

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
