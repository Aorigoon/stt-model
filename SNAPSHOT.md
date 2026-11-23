# Snapshot — where everything lives

This repo holds the STT v0 **code, configs, docs, logs, kernels, smoke
fixtures and eval text results**. Data, checkpoints and ONNX binaries live
on Kaggle (private datasets, account `zainislamicstudio`). Nothing here
is the only copy of anything except the files in this repo itself.

Snapshot verified 2026-11-23 (audit: local inventory + live Kaggle
`datasets files` first-page sizes + 18–19 Nov archival records in
`~/workspace/kaggle-upload-tmp/`).

## This repo

- `src/`, `scripts/`, `configs/` — current code (incl. the 23 Nov
  encoder adapter fix in `src/model/encoder.py`; differs from the
  training-time snapshot in 3 files: `encoder.py`, `rnnt_loss.py`,
  `scripts/package_kaggle.py`, plus `configs/v0.yaml` batch 8x4 vs 2x16)
- `tests/`, `docs/` (incl. `code_switching_plan.md`), `kaggle/` (s1–s4
  + bench kernel sources), top-level `*.md` + `*.log` + `monitor_*.sh`
- `smoke/` — dummy fixtures; `runs/` — smoke/smoke200 tiny checkpoints
- `eval_s1/` — text results only (WER JSONs, bench JSONs, RESULTS.md,
  ONNX_RESULTS_S4.md). No `.onnx` binaries here (see Kaggle).
- `kaggle_upload/TRAINING_PLAN.md` — the newer session-notes version
  (12,466 bytes, 14 Nov); the root `TRAINING_PLAN.md` is the 13 Nov plan
- `requirements.txt` — `pip freeze` of the training venv (the `.venv`
  itself, 1.4 GB, is NOT snapshotted — recreate from this file)

## Kaggle (private, zainislamicstudio)

| Local | Kaggle dataset | Notes |
|---|---|---|
| `data/processed/` (5.0 GB, 23,075 WAVs) | `stt-v0` | WAV sets verified identical (23,075/23,075, 0 diffs); incl. `vocab.json`, `data/train.jsonl`, `data/val.jsonl`, `data/per_lang/*.jsonl`, docs, configs, scripts (13 Nov versions) |
| `data/processed/*/manifest*.jsonl`, `audit_report.json` | `stt-v0-raw-misc-small` | under `processed-manifests/` (tar auto-extract doubled the path) |
| `data/raw/ar-cv/` | `stt-v0-raw-ar-a/b/c/d` | `ar-cv.tar` split into 800 MB parts; rejoin with `cat` in order |
| `data/raw/zh-cv/` | `stt-v0-raw-zh-a/b/c` | `zh-cv.tar` split into 800 MB parts |
| `data/raw/ur-cv/` | `stt-v0-raw-ur` | tar auto-extracted on Kaggle (`ur-cv/ur-cv/...`) |
| `data/raw/fleurs_ur_pk_train.parquet` | `stt-v0-raw-fleurs-a/b` | parts sum exactly to 1,598,115,208 bytes |
| `data/raw/train-clean-100.tar.gz` | `stt-v0-raw-librispeech-a/b` | parts sum exactly to 1,271,685,120 bytes |
| `data/raw/mls_spanish_train_0.parquet` | `stt-v0-raw-misc-small` | 485,542,064 bytes, exact |
| `data/raw/*.log`, `data/raw/ur21-check/` | `stt-v0-raw-misc-small` | under `misc/` (tar auto-extracted) |
| `checkpoints/s1/s2/s3/*/last.pt` | `stt-v0-ckpt-s1/s2/s3` | exact byte sizes verified live |
| `checkpoints/*/best.pt`, s3 `ckpt-022000/024000.pt`, s4 `final.pt`, train logs, session logs, s4 manifests, s4 code, s4 `configs/v0.yaml` | `stt-v0-ckpt-final` | s3 manifests verified identical to s4; s3 `last.pt` is NOT here (see ckpt-s3) |
| `eval_s1/` (s1 era: ONNX + WER) | `stt-v0-eval` | `onnx.tar` auto-extracted (`onnx/onnx/...`); s1 ONNX sizes verified live |
| `kaggle_ckpt_s1/s2/s3/last.pt` | `stt-v0-ckpt-s1/s2/s3` | local copies of the same files |

## Restore

- Data: download the `stt-v0-raw-*` datasets, `cat` the `.partNN` files
  in numeric order, `tar -xf` each archive; `stt-v0` extracts to the
  `kaggle_upload/` layout (WAVs under `data/processed/`).
- Checkpoints: `stt-v0-ckpt-final` (best/final) + `stt-v0-ckpt-s1/s2/s3`
  (`last.pt` each). `logs.tar`/`manifests.tar`/`code.tar` auto-extracted.
- Code: this repo. Env: `pip install -r requirements.txt`.

## Pending (not yet snapshotted)

- `eval_s1/onnx/s4/` ONNX binaries (~310 MB: fp32 encoder 166 MB +
  joint 19 MB + int8 v2/v3) — created 23 Nov, after the 18 Nov eval
  upload. Upload as a NEW Kaggle dataset `stt-v0-eval-s4` (do NOT make
  a new version of `stt-v0-eval` — versions replace everything).
  Exception: `s4/encoder_int8_v3.onnx` (43 MB) is already on GitHub in
  `Aorigoon/stt-test-app` (split `.part0`/`.part1`).
- Kaggle API rate-limited (429) during the 23 Nov audit — the s4 upload
  waits for a fresh attempt. Until it lands, do NOT delete
  `eval_s1/onnx/s4/` from the VM.
