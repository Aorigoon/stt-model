#!/usr/bin/env python3
"""Re-quantize the s1 fp32 ONNX export with MatMul/Gemm ONLY (no Conv).

Why: the v1 int8 files were quantized with quantize_dynamic defaults,
which included Conv -> ConvInteger nodes. ORT's ConvInteger kernel is
x86-only (MLAS); on Android ARM the encoder fails to load:
"Could not find an implementation for ConvInteger(10) node
'/encoder/subsample/conv1/Conv_quant'" (Note 30, 2026-11-14).

MatMulInteger / DynamicQuantizeLinear ARE supported on ARM, so
MatMul+Gemm dynamic quantization is safe. LSTM is left fp32 as well
(DynamicQuantizeLSTM is untested on ARM here; the predictor LSTM is
small).

Input: the SAME fp32 export as v1 (best.pt, see ONNX_RESULTS.md) —
no checkpoint change.
Output: encoder_int8_v2.onnx, joint_step_int8_v2.onnx next to this script.

Usage: .venv/bin/python eval_s1/onnx/quantize_matmul.py [--dir eval_s1/onnx/s4]
Operates on encoder.onnx / joint_step.onnx in the given directory
(default: this script's directory) and writes *_int8_v2.onnx next to them.
"""
import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="MatMul/Gemm-only dynamic quantization")
    ap.add_argument("--dir", default=str(HERE), help="directory holding the fp32 .onnx files")
    args = ap.parse_args()
    d = Path(args.dir)
    for name in ("encoder", "joint_step"):
        src = d / f"{name}.onnx"
        dst = d / f"{name}_int8_v2.onnx"
        print(f"quantizing {src.name} -> {dst.name} ...")
        quantize_dynamic(
            model_input=str(src),
            model_output=str(dst),
            op_types_to_quantize=["MatMul", "Gemm"],
            weight_type=QuantType.QInt8,
        )
        print(f"  wrote {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
