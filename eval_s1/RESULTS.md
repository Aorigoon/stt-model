# s1 checkpoint eval — local CPU, parallel to Kaggle s2 training

**Date:** 2026-11-14 ~09:15–09:30 PKT · **Kaggle untouched** (no kernels, no uploads, no quota use).
**Checkpoint dir:** `checkpoints/s1/runs/v0-s1/` (downloaded from s1 kernel output).

## What was evaluated

| Checkpoint | Step | Epoch | File |
|---|---|---|---|
| best.pt | 5000 | 7 | best val-WER checkpoint saved during s1 |
| last.pt | 8000 | 11 | latest checkpoint (saves every 2000 steps; s1 ended at step 8150) |

**Manifest:** `eval_s1/val_small.jsonl` — 75 utterances from the held-out val set
(`kaggle_upload/data/val.jsonl`, 459 rows), 15 shortest per language, paths
remapped to local `kaggle_upload/data/processed/`. Vocab `kaggle_upload/vocab.json`,
config `configs/base.yaml`, CPU (`~/workspace/stt-project/.venv/`).

## WER (75 utts, greedy decode) — zh is CER

| Lang | best.pt (ep 7) | last.pt (ep 11) |
|---|---|---|
| **overall** | **0.536** | **0.537** |
| ar | 1.029 | 0.971 |
| en | 0.645 | 0.560 |
| es | 0.420 | 0.445 |
| hi | 0.662 | 0.750 |
| zh (CER) | 0.468 | 0.564 |

So after 11.5 epochs the model gets roughly half the words right overall;
Spanish is strongest, English close behind, Arabic/Hindi weakest.
last.pt is NOT better than best.pt overall — training had roughly plateaued
on this small val subset by epoch 7 (per-language moves are mixed, ±0.1).
For reference, s1's own full-val (459 utt) WER at the end was 0.599.

## Latency + RTF (this shared VM CPU, 1.5 shared cores — NOT a phone benchmark)

| Metric | best.pt | last.pt |
|---|---|---|
| Final-chunk latency, Moonshine def. (VAD end → text), mean | 203 ms | 219 ms |
| p50 / p90 | 192 / 306 ms | 197 / 388 ms |
| RTF mean (streaming decode / audio duration) | 1.43 | 1.46 |
| RTF max | 1.99 | 2.00 |

RTF > 1 means decode on this throttled VM CPU is slower than realtime.
Phone (Note 30) + ONNX numbers will differ — this only shows the model runs
and roughly where it stands on weak CPU.

## Sample transcripts (streaming decode, best.pt)

| Lang | Expected | Predicted |
|---|---|---|
| en (2.3s) | STEPPING OUT OF HIS HIDING PLACE | stuping out of his highing place |
| es (10.2s) | que cesó ante aquella explosión como por encanto basta con esto dijo no quiero más | que se so ante aquella explosión como por en camto fasta con esto dijo no quiero más |
| ar (2.2s) | ممتاز. | أمتى س |
| hi (2.2s) | ٹھنڈی ہوا چل رہی تھی | انڈی اوجل دہیتھی |
| zh (2.3s) | 努伊利。 | 龙密利 |

Same clips with last.pt: en "staping out of his hiding place" (1 word off),
es slightly worse in places, ar/hi/zh still fragmentary. Full JSON:
`samples_result.json` (best.pt), `samples_last.json` (last.pt).

## Caveats

- Small subset (75/459 val utts, shortest clips) — indicative, not final numbers.
- ar WER > 1.0 on best.pt means insertions outnumber the reference words.
- Eval wall time: best.pt 3m54s, last.pt 4m08s, samples ~35s each.

## Files

- `eval_s1/eval_best.json`, `eval_s1/eval_last.json` — full WER + latency JSON
- `eval_s1/samples_result.json`, `eval_s1/samples_last.json` — sample transcripts
- `eval_s1/val_small.jsonl`, `eval_s1/samples.jsonl` — manifests used
- `eval_s1/transcribe_samples.py` — sample transcription script
