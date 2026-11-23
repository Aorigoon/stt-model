#!/usr/bin/env python3
"""Export the model to ONNX for later phone deployment.

Exports two graphs:
  encoder.onnx    -- log-mel (1, T, 80) + lengths + lang id -> encoder frames
  joint_step.onnx -- one greedy-decoding step: encoder frame + previous
                     token + LSTM state -> logits + new LSTM state

Together they are enough to run greedy streaming decoding on device
(encode chunks with encoder.onnx, loop joint_step.onnx per frame).

A trained checkpoint is needed for a *useful* export. Without
--checkpoint the script exports a randomly initialised model, which only
validates the export pipeline (shapes, ops, runtime check). Both graphs
are verified against PyTorch with onnxruntime after export.

Usage:
    python scripts/export_onnx.py --config configs/base.yaml \
        --vocab runs/base/vocab.json --checkpoint runs/base/best.pt \
        --output-dir onnx/

Requires the `onnx` package (torch.onnx.export dependency). If it is not
installed, the script exits with a clear error instead of exporting.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

try:
    import onnx  # noqa: F401  (required by torch.onnx.export)
except ImportError:
    print("[onnx] ERROR: the `onnx` package is not installed in this environment, "
          "so torch.onnx.export cannot run here.")
    print("[onnx] Install it with `pip install onnx` (and `onnxscript` for the "
          "dynamo exporter), then re-run this script. No files were written.")
    sys.exit(2)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.model.transducer import PredictorJointStep, StreamingTransducer
from src.tokenizer import CharTokenizer


class EncoderExport(nn.Module):
    """Wrapper exposing the encoder with tensor inputs for ONNX."""

    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder

    def forward(self, mel, mel_lengths, lang_ids):
        enc, out_lengths = self.encoder(mel, mel_lengths, lang_ids)
        return enc, out_lengths


def verify_onnx(onnx_path, torch_outputs, ort_inputs, names):
    import numpy as np
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(None, ort_inputs)
    diffs = {}
    for name, t_out, o_out in zip(names, torch_outputs, ort_outs):
        t_np = t_out.detach().cpu().numpy()
        diffs[name] = float(np.abs(t_np - o_out).max())
    return diffs


def main():
    ap = argparse.ArgumentParser(description="Export model to ONNX")
    ap.add_argument("--config", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--opset", type=int, default=14)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tokenizer = CharTokenizer.load(args.vocab)
    model = StreamingTransducer(cfg, tokenizer.vocab_size)
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        print(f"[onnx] loaded checkpoint {args.checkpoint}")
    else:
        print("[onnx] WARNING: no checkpoint -- exporting RANDOMLY INITIALISED weights "
              "(pipeline validation only)")
    model.eval()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {}

    # --- encoder -------------------------------------------------------
    enc_mod = EncoderExport(model)
    T = 200  # dummy 2 s utterance (200 mel frames)
    mel = torch.randn(1, T, cfg.frontend.n_mels)
    mel_lengths = torch.tensor([T])
    lang_ids = torch.tensor([0])
    with torch.no_grad():
        torch_enc, torch_lens = enc_mod(mel, mel_lengths, lang_ids)
    enc_path = out_dir / "encoder.onnx"
    torch.onnx.export(
        enc_mod,
        (mel, mel_lengths, lang_ids),
        enc_path,
        input_names=["mel", "mel_lengths", "lang_ids"],
        output_names=["enc", "out_lengths"],
        dynamic_axes={"mel": {1: "time"}, "enc": {1: "enc_time"}},
        opset_version=args.opset,
        # Legacy exporter: the dynamo exporter needs `onnxscript`, which is
        # not installed in this venv (and we do not install packages here).
        dynamo=False,
    )
    diffs = verify_onnx(
        enc_path,
        [torch_enc, torch_lens],
        {"mel": mel.numpy(), "mel_lengths": mel_lengths.numpy(), "lang_ids": lang_ids.numpy()},
        ["enc", "out_lengths"],
    )
    print(f"[onnx] encoder.onnx ({enc_path.stat().st_size / 1e6:.1f} MB), "
          f"max |torch - ort| diff: {diffs}")
    report["encoder"] = {"path": str(enc_path), "max_diff": diffs}

    # --- predictor + joint step ----------------------------------------
    step_mod = PredictorJointStep(model)
    d = cfg.model.d_model
    hidden = cfg.model.predictor_hidden
    n_layers = cfg.model.predictor_layers
    enc_frame = torch.randn(1, d)
    token = torch.tensor([0])
    h = torch.zeros(n_layers, 1, hidden)
    c = torch.zeros(n_layers, 1, hidden)
    with torch.no_grad():
        torch_logits, torch_h, torch_c = step_mod(enc_frame, token, h, c)
    step_path = out_dir / "joint_step.onnx"
    torch.onnx.export(
        step_mod,
        (enc_frame, token, h, c),
        step_path,
        input_names=["enc_frame", "token", "h", "c"],
        output_names=["logits", "h_out", "c_out"],
        opset_version=args.opset,
        dynamo=False,  # see encoder export note above
    )
    diffs = verify_onnx(
        step_path,
        [torch_logits, torch_h, torch_c],
        {"enc_frame": enc_frame.numpy(), "token": token.numpy(),
         "h": h.numpy(), "c": c.numpy()},
        ["logits", "h_out", "c_out"],
    )
    print(f"[onnx] joint_step.onnx ({step_path.stat().st_size / 1e6:.1f} MB), "
          f"max |torch - ort| diff: {diffs}")
    report["joint_step"] = {"path": str(step_path), "max_diff": diffs}

    with open(out_dir / "export_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"[onnx] wrote {out_dir / 'export_report.json'}")


if __name__ == "__main__":
    main()
