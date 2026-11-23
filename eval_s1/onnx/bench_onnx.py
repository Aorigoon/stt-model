#!/usr/bin/env python3
"""Benchmark ONNX encoder + joint_step on local CPU.

Mirrors scripts/evaluate.py measure_latency (Moonshine definition:
VAD end -> text, audio in memory, final chunk + finalize only) and RTF,
but with onnxruntime sessions instead of PyTorch.

IMPORTANT differences vs the PyTorch streaming path (see ONNX_RESULTS.md):
- encoder.onnx is the OFFLINE full-sequence encoder, not the streaming
  forward_chunk. RTF is measured with one encoder call over the full
  utterance mel (total work), plus a chunked variant (encoder per 80 ms
  chunk, stateless) that mirrors the streaming call pattern.
- Final-chunk latency encodes ONLY the last chunk's mel frames with
  encoder.onnx (no left context) + greedy loop on the resulting frames.
  The compute is representative of the incremental work after VAD end;
  the outputs are not used for WER here.
- The exported encoder was traced with lang_ids=[0]: the `rows.any()`
  adapter routing baked in, so ONLY the English adapter is ever applied
  (other languages get no adapter). WER sanity is therefore English-only.

Usage:
    python eval_s1/onnx/bench_onnx.py --encoder eval_s1/onnx/encoder.onnx \
        --joint eval_s1/onnx/joint_step.onnx --manifest eval_s1/val_small.jsonl \
        --vocab kaggle_upload/vocab.json --config configs/base.yaml \
        --output eval_s1/onnx/bench_fp32.json
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.config import load_config
from src.data import read_manifest
from src.frontend import MelFrontend, StreamingMelFrontend
from src.tokenizer import CharTokenizer, to_wer_text


class OnnxTransducer:
    def __init__(self, encoder_path, joint_path, cfg, threads=0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads and threads > 0:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
        self.enc = ort.InferenceSession(str(encoder_path), sess_options=opts,
                                        providers=["CPUExecutionProvider"])
        self.joint = ort.InferenceSession(str(joint_path), sess_options=opts,
                                          providers=["CPUExecutionProvider"])
        self.cfg = cfg
        self.d_model = cfg.model.d_model
        self.hidden = cfg.model.predictor_hidden
        self.n_layers = cfg.model.predictor_layers
        self.max_symbols = cfg.decoding.max_symbols_per_frame
        self.blank_id = cfg.decoding.blank_id
        self.lang_to_id = {lang: i for i, lang in enumerate(cfg.model.languages)}

    def encode(self, mel_np, lang_id):
        """mel_np: (T, 80) float32 -> enc frames (T', d) float32."""
        out = self.enc.run(
            None,
            {
                "mel": mel_np[np.newaxis, :, :].astype(np.float32),
                "mel_lengths": np.array([mel_np.shape[0]], dtype=np.int64),
                "lang_ids": np.array([lang_id], dtype=np.int64),
            },
        )
        enc, lengths = out
        return enc[0, : int(lengths[0])]

    def greedy_loop(self, enc_np):
        """Greedy loop over encoder frames (T', d). Returns token id list.

        joint_step(enc_frame, token, h, c) runs predictor.step(token) THEN
        the joint, so each frame's first call re-feeds the last emitted
        token from its saved pre-token state (deterministic recompute --
        matches PyTorch greedy semantics; see ONNX_RESULTS.md).
        """
        emissions = []
        h = np.zeros((self.n_layers, 1, self.hidden), dtype=np.float32)
        c = np.zeros((self.n_layers, 1, self.hidden), dtype=np.float32)
        token = self.blank_id
        h_pre, c_pre = h, c
        for frame_idx in range(enc_np.shape[0]):
            enc_frame = enc_np[frame_idx:frame_idx + 1].astype(np.float32)
            for _ in range(self.max_symbols):
                logits, h_post, c_post = self.joint.run(
                    None,
                    {
                        "enc_frame": enc_frame,
                        "token": np.array([token], dtype=np.int64),
                        "h": h_pre,
                        "c": c_pre,
                    },
                )
                t = int(np.argmax(logits, axis=-1)[0])
                if t == self.blank_id:
                    break
                emissions.append(t)
                token, h_pre, c_pre = t, h_post, c_post
        return emissions

    def decode_offline(self, mel_np, lang):
        enc = self.encode(mel_np, self.lang_to_id[lang])
        return self.greedy_loop(enc)


def measure(model, tokenizer, cfg, rows, max_utterances=20):
    """Moonshine latency + RTF, mirroring evaluate.py measure_latency."""
    chunk_samples = cfg.model.chunk_ms * cfg.frontend.sample_rate // 1000
    mel_offline = MelFrontend(cfg)
    latencies_ms, rtfs_offline, rtfs_chunked = [], [], []
    breakdown = {"frontend_ms": [], "encoder_ms": [], "joint_ms": []}
    for row in rows[:max_utterances]:
        wav, sr = sf.read(row["path"], dtype="float32", always_2d=False)
        assert sr == cfg.frontend.sample_rate
        wav_t = torch.from_numpy(wav)
        duration_s = wav_t.numel() / sr
        lang_id = model.lang_to_id[row["lang"]]

        # --- RTF pass (offline): full mel, one encoder call, full loop.
        t_start = time.perf_counter()
        mel = mel_offline(wav_t).numpy()
        enc = model.encode(mel, lang_id)
        model.greedy_loop(enc)
        rtfs_offline.append((time.perf_counter() - t_start) / duration_s)

        # --- RTF pass (chunked): encoder per 80 ms chunk, stateless.
        frontend = StreamingMelFrontend(cfg)
        t_start = time.perf_counter()
        for i in range(0, wav_t.numel(), chunk_samples):
            m = frontend.feed(wav_t[i:i + chunk_samples]).numpy()
            if m.shape[0]:
                enc_c = model.encode(m, lang_id)
                model.greedy_loop(enc_c)
        tail = frontend.flush().numpy()
        if tail.shape[0]:
            enc_c = model.encode(tail, lang_id)
            model.greedy_loop(enc_c)
        rtfs_chunked.append((time.perf_counter() - t_start) / duration_s)

        # --- Timed pass: feed all but last chunk, time final chunk + finalize.
        frontend = StreamingMelFrontend(cfg)
        chunks = [wav_t[i:i + chunk_samples] for i in range(0, wav_t.numel(), chunk_samples)]
        for ch in chunks[:-1]:
            frontend.feed(ch)
        t_fe = t_enc = t_joint = 0.0
        t0 = time.perf_counter()
        last_mel = None
        if chunks:
            t1 = time.perf_counter()
            last_mel = frontend.feed(chunks[-1]).numpy()
            t_fe += time.perf_counter() - t1
        if last_mel is not None and last_mel.shape[0]:
            t1 = time.perf_counter()
            enc_last = model.encode(last_mel, lang_id)
            t_enc += time.perf_counter() - t1
            t1 = time.perf_counter()
            model.greedy_loop(enc_last)
            t_joint += time.perf_counter() - t1
        t1 = time.perf_counter()
        tail = frontend.flush().numpy()
        t_fe += time.perf_counter() - t1
        if tail.shape[0]:
            t1 = time.perf_counter()
            enc_tail = model.encode(tail, lang_id)
            t_enc += time.perf_counter() - t1
            t1 = time.perf_counter()
            model.greedy_loop(enc_tail)
            t_joint += time.perf_counter() - t1
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        breakdown["frontend_ms"].append(t_fe * 1000.0)
        breakdown["encoder_ms"].append(t_enc * 1000.0)
        breakdown["joint_ms"].append(t_joint * 1000.0)

    latencies_ms.sort()

    def stats(xs):
        return {
            "mean": statistics.mean(xs),
            "p50": statistics.median(xs),
            "p90": xs[int(0.9 * (len(xs) - 1))] if xs else None,
            "max": max(xs) if xs else None,
        }

    return {
        "n": len(latencies_ms),
        "final_chunk_latency_ms": stats(latencies_ms),
        "breakdown_ms": {k: {"mean": statistics.mean(v), "max": max(v)}
                         for k, v in breakdown.items()},
        "rtf_offline": {"mean": statistics.mean(rtfs_offline), "max": max(rtfs_offline)},
        "rtf_chunked": {"mean": statistics.mean(rtfs_chunked), "max": max(rtfs_chunked)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--joint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--vocab", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--output", default=None)
    ap.add_argument("--threads", type=int, default=0, help="ORT intra-op threads (0=auto)")
    ap.add_argument("--latency-utterances", type=int, default=20)
    ap.add_argument("--wer-lang", default="en")
    ap.add_argument("--wer-n", type=int, default=15)
    ap.add_argument("--skip-wer", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    tokenizer = CharTokenizer.load(args.vocab)
    model = OnnxTransducer(args.encoder, args.joint, cfg, threads=args.threads)
    rows = read_manifest(args.manifest)

    # --- adapter check: does lang_ids change the encoder output?
    import jiwer  # noqa: F401  (fail early if missing)
    mel_offline = MelFrontend(cfg)
    probe_row = rows[0]
    wav, _ = sf.read(probe_row["path"], dtype="float32", always_2d=False)
    mel_p = mel_offline(torch.from_numpy(wav)).numpy()
    enc0 = model.encode(mel_p, 0)
    enc2 = model.encode(mel_p, 2)
    adapter_diff = float(np.abs(enc0 - enc2).max()) if enc0.shape == enc2.shape else None
    print(f"[onnx-bench] adapter check: max|enc(lang0)-enc(lang2)| = {adapter_diff}")

    lat = measure(model, tokenizer, cfg, rows, args.latency_utterances)
    print(f"[onnx-bench] final-chunk latency: mean {lat['final_chunk_latency_ms']['mean']:.1f} ms, "
          f"p50 {lat['final_chunk_latency_ms']['p50']:.1f} ms, "
          f"p90 {lat['final_chunk_latency_ms']['p90']:.1f} ms (n={lat['n']})")
    print(f"[onnx-bench] breakdown (mean): frontend {lat['breakdown_ms']['frontend_ms']['mean']:.1f} ms, "
          f"encoder {lat['breakdown_ms']['encoder_ms']['mean']:.1f} ms, "
          f"joint {lat['breakdown_ms']['joint_ms']['mean']:.1f} ms")
    print(f"[onnx-bench] RTF offline: mean {lat['rtf_offline']['mean']:.3f}, "
          f"max {lat['rtf_offline']['max']:.3f}")
    print(f"[onnx-bench] RTF chunked: mean {lat['rtf_chunked']['mean']:.3f}, "
          f"max {lat['rtf_chunked']['max']:.3f}")

    result = {"encoder": args.encoder, "joint": args.joint, "threads": args.threads,
              "adapter_lang0_vs_lang2_maxdiff": adapter_diff, "latency": lat}

    if not args.skip_wer:
        import jiwer
        wer_rows = [r for r in rows if r["lang"] == args.wer_lang][: args.wer_n]
        refs, hyps, samples = [], [], []
        for r in wer_rows:
            wav, _ = sf.read(r["path"], dtype="float32", always_2d=False)
            mel = mel_offline(torch.from_numpy(wav)).numpy()
            ids = model.decode_offline(mel, r["lang"])
            hyp = tokenizer.decode(ids)
            refs.append(to_wer_text(r["transcript"], r["lang"]))
            hyps.append(to_wer_text(hyp, r["lang"]))
            samples.append({"ref": r["transcript"], "hyp": hyp})
        wer = jiwer.wer(refs, hyps) if refs else None
        print(f"[onnx-bench] WER ({args.wer_lang}, n={len(wer_rows)}): {wer:.4f}")
        result["wer"] = {"lang": args.wer_lang, "n": len(wer_rows), "wer": wer,
                         "samples": samples}

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2, ensure_ascii=False)
        print(f"[onnx-bench] wrote {args.output}")


if __name__ == "__main__":
    main()
