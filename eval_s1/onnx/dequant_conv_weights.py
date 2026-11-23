#!/usr/bin/env python3
"""Weight-only int8 storage for Conv weights (fp32 compute preserved).

Why: the MatMul-only int8 encoder (v2) is 48.8 MB — too large for the
GitHub API (blobs + contents APIs both 422 above ~35-48 MB), and there
is no git-push route (no gh auth, PAT is api.github.com-only).
Conv weights are 18.9 MB fp32 of the 48.0 MB total.

What this does: for each Conv node, per-channel (axis=0, symmetric)
int8-quantize its fp32 weight initializer and insert a DequantizeLinear
node that restores fp32 weights at load time. The Conv itself still runs
in fp32 — NO ConvInteger / QLinearConv / activation quantization.

ARM safety: DequantizeLinear is a generic elementwise CPU kernel present
in every ORT build (unlike ConvInteger, which is x86/MLAS-only). The
nodes feed ONLY Conv weight inputs — no activation-path Q/DQ.

Accuracy: per-channel int8 weight rounding (~0.4% rel. error) is the
same order as the dynamic MatMul quantization already in the file;
WER is re-verified with bench_onnx.py after this step.

Usage: .venv/bin/python eval_s1/onnx/dequant_conv_weights.py [--dir eval_s1/onnx/s4]
  in:  <dir>/encoder_int8_v2.onnx
  out: <dir>/encoder_int8_v3.onnx
"""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="Weight-only int8 storage for Conv weights")
    ap.add_argument("--dir", default=str(HERE), help="directory holding encoder_int8_v2.onnx")
    args = ap.parse_args()
    SRC = Path(args.dir) / "encoder_int8_v2.onnx"
    DST = Path(args.dir) / "encoder_int8_v3.onnx"
    model = onnx.load(str(SRC))
    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    n_converted = 0
    saved_bytes = 0
    new_nodes = []
    new_inits = []
    remove_names = set()

    for node in list(graph.node):
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        w_name = node.input[1]
        w_init = inits.get(w_name)
        if w_init is None:
            print(f"  SKIP {node.name or w_name}: weight not an initializer")
            continue
        w = numpy_helper.to_array(w_init)
        if w.dtype != np.float32:
            print(f"  SKIP {w_name}: dtype {w.dtype}")
            continue
        # Per-output-channel symmetric int8, axis=0.
        flat = w.reshape(w.shape[0], -1)
        amax = np.abs(flat).max(axis=1)
        scales = np.where(amax > 0, amax / 127.0, 1e-8).astype(np.float32)
        zp = np.zeros(w.shape[0], dtype=np.int8)
        q = np.round(flat / scales[:, None]).clip(-127, 127).astype(np.int8)
        q = q.reshape(w.shape)

        q_name = w_name + "_int8"
        s_name = w_name + "_scale"
        z_name = w_name + "_zp"
        dq_out = w_name + "_dequant"
        new_inits.append(numpy_helper.from_array(q, q_name))
        new_inits.append(numpy_helper.from_array(scales, s_name))
        new_inits.append(numpy_helper.from_array(zp, z_name))
        new_nodes.append(
            helper.make_node(
                "DequantizeLinear",
                [q_name, s_name, z_name],
                [dq_out],
                name=(node.name or w_name) + "/weight_dequant",
                axis=0,
            )
        )
        node.input[1] = dq_out
        remove_names.add(w_name)
        saved_bytes += w.nbytes - q.nbytes
        n_converted += 1

    # Rebuild initializer list without the old fp32 weights, plus new ones.
    del graph.initializer[:]
    graph.initializer.extend(i for i in inits.values() if i.name not in remove_names)
    graph.initializer.extend(new_inits)
    # DequantizeLinear nodes must precede their Conv (topological order).
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.node.extend(nodes)

    onnx.save(model, str(DST))
    print(f"converted {n_converted} Conv weights, saved {saved_bytes / 1e6:.1f} MB")
    print(f"wrote {DST} ({DST.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
