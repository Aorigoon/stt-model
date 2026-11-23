# ONNX export + quantize — s4 checkpoint (FINAL v0, 35 epochs)

**Date:** 2026-11-15 · **Checkpoint:** `checkpoints/s4/runs/v0-s4/best.pt`
(step 24,710, 35/35 epochs, final val WER 0.5347, en 0.4504).
Config `configs/v0.yaml` verified against the checkpoint: vocab 3,354,
no missing/unexpected keys, 46.13M params.
**Directory:** `eval_s1/onnx/s4/` (s1 files in `eval_s1/onnx/` untouched).

## Adapter fix (the s1 export bug, now fixed at the root)

`s1` traced with `lang_ids=[0]` and the `rows.any()` guard in
`ConformerEncoder._apply_adapters` (`src/model/encoder.py`) baked in only
the English adapter. Fix: removed the data-dependent guard — the
`torch.where` chain per language is mathematically identical (each row
matches exactly one language; verified equivalence max diff 0.0) and now
traces all 5 adapters, selected at runtime by the `lang_ids` input.
`tests/test_streaming.py`: all 7 pass with the fix.

Verification (real English utterance, 231 mel frames, onnxruntime):
- ONNX lang0 vs lang2 max diff **4.37**, lang0 vs lang4 **4.54**,
  lang2 vs lang4 **3.61** (was 0.0 in s1) — adapters switch at runtime.
  PyTorch lang0 vs lang2 is 4.3696404; ONNX gives 4.3696394.
- ONNX vs PyTorch per language: lang0 **2.38e-06**, lang2 2.09e-06,
  lang4 2.62e-06.

## Files

| File | Size | Notes |
|---|---|---|
| `encoder.onnx` | 166.1 MB | fp32, all 5 adapters (s1 was 134.2 MB, en-only) |
| `joint_step.onnx` | 19.1 MB | fp32, same as s1 |
| `encoder_int8_v2.onnx` | 57.2 MB | MatMul/Gemm-only dynamic int8 (intermediate) |
| `joint_step_int8_v2.onnx` | 12.9 MB | MatMul/Gemm-only dynamic int8 — **ship this** |
| `encoder_int8_v3.onnx` | 43.1 MB | v2 + weight-only int8 Conv weights — **ship this** |

Ship pair (v1.0.1 recipe): **encoder_int8_v3.onnx + joint_step_int8_v2.onnx**.

## Node counts (final files)

- `encoder_int8_v3.onnx`: **0 ConvInteger, 0 QLinearConv, 0 QuantizeLinear**;
  38 DequantizeLinear (all feeding Conv weight inputs only), 217 MatMulInteger,
  193 DynamicQuantizeLinear, 38 Conv (fp32 compute). Remaining fp32
  initializers total 0.8 MB (biases) — nothing left to squeeze in-recipe.
- `joint_step_int8_v2.onnx`: **0 ConvInteger / QLinearConv / QuantizeLinear**;
  3 MatMulInteger, LSTM stays fp32.

## Size note

v3 encoder is 43.1 MB, not ~35 MB: the 4 extra adapters (now correctly
included) add ~8.4 MB at int8 vs s1's 34.7 MB. s1 notes put the GitHub API
failure zone at ~35–48 MB (48.8 MB failed); 43.1 MB is inside the grey
zone — upload may or may not go through. An English-only export would be
~35 MB but would drop the other 4 adapters; not built (out of scope).

## WER — English, val_small first 15 en utterances

| Config | en WER |
|---|---|
| PyTorch best.pt | 0.4826 |
| ONNX fp32 | 0.4826 |
| ONNX int8 (v3 enc + v2 joint) | 0.4826 |

Quantization cost on this subset: **0.0000**. (s1: 0.6409 int8 vs 0.6448 fp32.)

## Latency — 1 thread, same 20 utterances, Moonshine definition

| Config | mean | p50 | p90 | RTF offline | RTF chunked |
|---|---|---|---|---|---|
| ONNX fp32 | 49.9 ms | 32.1 ms | 80.9 ms | 0.070 | 0.626 |
| ONNX int8 v3 | 49.7 ms | 52.0 ms | 83.2 ms | 0.055 | 0.482 |

Same as s1: int8 does not help latency on this VM CPU (noise dominates;
p50 swung 32 → 52 ms between runs). VM CPU ≠ phone; on-device numbers
still needed. Bench JSONs: `bench_fp32_t1.json`, `bench_int8_v3_t1.json`.

## Pending (out of scope, not built)

Stateful streaming ONNX export (the app uses offline decode for now).
