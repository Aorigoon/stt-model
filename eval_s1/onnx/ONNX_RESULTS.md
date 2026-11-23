# ONNX latency benchmark — s1 checkpoint (best.pt), local CPU

**Date:** 2026-11-14 ~09:30–09:45 PKT · **Kaggle untouched** (no kernels, no uploads, no quota use).
**Question:** can latency get near 50–60 ms? **Answer: yes, already there on this VM CPU**
(ONNX fp32, 1 thread: mean 48.5 ms, p50 29 ms) — but p90 is 82 ms, and **this VM CPU
is NOT the phone**. Real Note 30 numbers still need measuring on-device.

## Export (first try, no fixes needed)

`onnx` 1.23.2 + `onnxruntime` 1.31.1 were already in the venv (no install needed).
`scripts/export_onnx.py` ran clean in ~16 s:

| Graph | Size | Max \|torch − ort\| diff |
|---|---|---|
| encoder.onnx | 134.2 MB | 3.3e-06 |
| joint_step.onnx | 19.1 MB | 6.7e-06 (logits) |

## Latency — Moonshine definition (VAD end → text, final chunk + finalize)

Same 20 utterances as the PyTorch eval (`eval_s1/val_small.jsonl`, first 20).
PyTorch reference (`eval_s1/RESULTS.md`, best.pt): **mean 203 ms, p50 192 ms, p90 306 ms**,
RTF 1.43.

| Config | Latency mean | p50 | p90 | RTF offline | RTF chunked |
|---|---|---|---|---|---|
| **PyTorch** (n=20) | 203 ms | 192 ms | 306 ms | 1.43 | — |
| **ONNX fp32, default threads** (n=20) | 97.7 ms | 97.8 ms | 160.2 ms | 0.203 | 2.261 |
| **ONNX fp32, 1 thread** (n=20) | **48.5 ms** | **29.3 ms** | 82.5 ms | 0.071 | 0.506 |
| ONNX fp32, 2 threads (n=10) | 73.1 ms | 88.6 ms | 98.6 ms | 0.115 | 1.198 |
| ONNX fp32, 4 threads (n=10) | 125.3 ms | 115.0 ms | 177.6 ms | 0.258 | 2.284 |
| **ONNX int8, 1 thread** (n=20) | 54.1 ms | 69.2 ms | 81.6 ms | 0.106 | 0.533 |

Breakdown of the final-chunk latency (fp32, 1 thread, n=20): frontend 2.1 ms,
**encoder 44.3 ms**, joint loop 2.1 ms. The encoder is ~90% of the time.

## What the numbers say

- **ONNX alone halves latency** (203 → 98 ms) and makes RTF 7x faster (1.43 → 0.20).
- **1 thread is fastest on this shared VM CPU.** More threads hurt: thread-sync
  overhead on tiny inputs + only 1.5 shared cores. 1 thread: 48.5 ms mean.
  (On the phone, thread count will need its own measurement — same principle
  may or may not hold on the G99.)
- **int8 does NOT help latency here** (54.1 vs 48.5 ms mean; RTF slightly worse).
  Dynamic quant adds dequant overhead per op and the inputs are tiny, so the
  int8 matmul win never shows. int8's win is size: encoder 134 → 35 MB,
  joint 19 → 5 MB — useful for the phone app, not for speed here.
- **WER cost of int8 is negligible:** en WER 0.6525 vs fp32 ONNX 0.6448 (+0.008),
  15 utterances. And fp32 ONNX WER (0.6448) exactly matches PyTorch (0.645) —
  the ONNX decode is verified equivalent on English.
- **p90 (~82 ms) is still above 60 ms** in every config. Mean is in the 50–60 ms
  band, tail is not. Run-to-run noise on this shared CPU is large (p50 swung
  29 → 69 ms between the fp32 and int8 runs on identical settings) — treat
  single-digit-ms differences as noise; the p90s (~82 ms) were stable.

## Caveats (read before quoting numbers)

1. **VM CPU ≠ phone.** This VM has 4 vCPUs / 1.5 shared cores of server CPU.
   The Note 30 (Helio G99) is a different chip; phone + ONNX Runtime mobile
   numbers must be measured on-device before claiming 50–60 ms.
2. **Final-chunk latency encodes only the last chunk's mel frames** (8 frames,
   no left context) + greedy loop. That is representative of the incremental
   compute after VAD end, but it is not a full streaming run — the exported
   encoder is the offline full-sequence encoder, not the streaming
   `forward_chunk` (no cached K/V state). A stateful streaming ONNX export
   is still needed for the real app.
3. **Chunked RTF (0.51 @ 1 thread) is much worse than offline RTF (0.07)** —
   per-chunk encoder calls carry ORT dispatch overhead. Same lesson as (2):
   the current export is built for offline use; streaming needs its own export.
4. **Adapter bug in the export:** the encoder was traced with `lang_ids=[0]`,
   so the `rows.any()` adapter routing baked in — only the English adapter is
   ever applied; other languages get NO adapter. Verified: encoder output
   differs between lang 0 and lang 2 (max diff 3.06 = the adapter's
   contribution). WER sanity above is English-only for this reason. Fix before
   phone deployment: export per-language encoders, or trace with a dynamic
   lang branch.
5. The 80 ms audio-chunk buffering is NOT in these numbers (Moonshine's
   definition excludes it, same as the PyTorch eval). End-to-end mic→screen
   will be higher.

## v2 re-quantization (2026-11-14 ~10:45 PKT) — ARM fix

The v1 int8 files failed to load on the Note 30: `Could not find an
implementation for ConvInteger(10)` — `quantize_dynamic` defaults had
quantized all 38 Conv layers, and ORT's ConvInteger kernel is x86-only.
Re-quantized from the SAME fp32 export (best.pt, no checkpoint change)
with `op_types_to_quantize=['MatMul', 'Gemm']` (`quantize_matmul.py`):
encoder 48.8 MB (38 Conv stay fp32, 121 MatMulInteger, **0 ConvInteger**),
joint 12.9 MB (LSTM stays fp32, no DynamicQuantizeLSTM). Verified:
ORT load OK, en WER **0.6409** (n=15; fp32 was 0.6448, v1 int8 0.6525),
final-chunk latency mean 44.2 ms / p50 24.6 / p90 78.0 (1 thread, n=20)
(`bench_int8_v2_t1.json`).

**v3 (same day):** the v2 encoder (48.8 MB) was too large for the GitHub
API (blobs + contents APIs both 422; no git-push route — no gh auth, PAT
is api.github.com-only). Conv weights were stored as weight-only int8 with
a per-channel DequantizeLinear restoring fp32 at load
(`dequant_conv_weights.py`): 38 DequantizeLinear nodes feeding ONLY Conv
weight inputs, Conv compute still fp32, still **0 ConvInteger /
QLinearConv / QuantizeLinear**. Encoder 34.7 MB — same size class as v1,
which the blob API accepted. WER re-verified on v3 (see
`bench_int8_v3_t1.json`). **v3 encoder + v2 joint shipped in STT Test
v1.0.1.**

## Files

- `eval_s1/onnx/encoder.onnx`, `joint_step.onnx` — fp32 export (+ `export_report.json`)
- `eval_s1/onnx/encoder_int8.onnx`, `joint_step_int8.onnx` — dynamic int8
- `eval_s1/onnx/bench_onnx.py` — benchmark script (mirrors `scripts/evaluate.py`)
- `eval_s1/onnx/bench_fp32.json` — fp32, default threads, n=20 + en WER
- `eval_s1/onnx/bench_fp32_t1_n20.json` — fp32, 1 thread, n=20
- `eval_s1/onnx/bench_fp32_t1.json`, `bench_fp32_t2.json`, `bench_fp32_t4.json` — thread sweep, n=10
- `eval_s1/onnx/bench_int8_t1.json` — int8, 1 thread, n=20 + en WER
