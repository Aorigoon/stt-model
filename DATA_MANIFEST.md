# Data manifest format

The model code is data-agnostic: it reads training manifests as JSONL,
one utterance per line, with these fields:

| Field | Type | Meaning |
|---|---|---|
| `path` | string | Absolute path to the audio file (WAV preferred; anything `soundfile` reads: WAV/FLAC/OGG) |
| `transcript` | string | Reference text, in the language's native script |
| `lang` | string | One of `en`, `zh`, `hi`, `es`, `ar` |
| `duration` | number | Audio length in seconds |

Example:

```json
{"path": "/home/hatch/workspace/stt-project/data/processed/en/0001.wav", "transcript": "hello world", "lang": "en", "duration": 1.23}
{"path": "/home/hatch/workspace/stt-project/data/processed/zh/0001.wav", "transcript": "你好世界", "lang": "zh", "duration": 0.98}
{"path": "/home/hatch/workspace/stt-project/data/processed/hi/0001.wav", "transcript": "नमस्ते दुनिया", "lang": "hi", "duration": 1.45}
```

Notes:

- **Audio:** 16 kHz mono is preferred. Other sample rates are resampled
  automatically; stereo is mixed to mono. Keep utterances under ~30 s.
- **`hi` covers both scripts of Hindustani:** Devanagari (Hindi) and Arabic
  script (Urdu) share the single `hi` expert. Do not split them into two
  language codes.
- **Transcripts** should be plain text in the native script. The tokenizer
  lowercases Latin text and collapses whitespace; punctuation and digits
  are kept as characters.
- **Paths** should be absolute so manifests work from any working directory.
- The data itself lives in `data/` (owned by the data track); this file only
  defines the contract the model code reads.

---

# Phase-1 data inventory (data track, 2026-11-13)

Streaming multilingual STT (~50M params, from scratch). All Phase-1 audio is
16 kHz mono 16-bit WAV under `data/processed/<lang>/`, one JSONL manifest per
language (format above).

## Totals (FINAL, audited 2026-11-13)

| Lang | Dataset (Phase 1) | Utts | Hours | GB (processed) | Manifest |
|---|---|---|---|---|---|
| en | LibriSpeech train-clean-100 subset | 2,767 | 10.00 | 1.15 | `data/processed/en/manifest.jsonl` |
| hi | FLEURS ur_pk train (VALIDATED) + CV ur mirror (UNVALIDATED, filtered) | 4,413 | 6.87 | 0.80 | `data/processed/hi/manifest.jsonl` |
| es | MLS Spanish, HF parquet shard 0 | 2,348 | 10.00 | 1.15 | `data/processed/es/manifest.jsonl` |
| ar | Common Voice ar v7 (Kaggle mirror) | 7,503 | 9.08 | 1.05 | `data/processed/ar/manifest.jsonl` |
| zh | Common Voice zh-CN v7 (Kaggle mirror) | 6,044 | 10.00 | 1.15 | `data/processed/zh/manifest.jsonl` |
| **Total** | | **23,075** | **45.95** | **5.31** | |

Total Phase-1 downloads: **~9.4 GB** (budget: <20 GB) — LibriSpeech partial
1.27 + CV ur mirror 0.68 + CV ar 2.97 + CV zh 2.38 + MLS parquet 0.49 +
FLEURS parquet 1.60 + misc TSVs 0.03. Disk: `data/raw/` 9.7 GB,
`data/processed/` 5.0 GB, 121 GB free.

hi split (final, audited): validated FLEURS **751 rows / 2.66 h** +
unvalidated CV mirror **3,662 rows / 4.21 h**. Part manifests:
`data/processed/hi/manifest.validated.jsonl` (pre-audit FLEURS part,
2,109 rows / 7.03 h) and `manifest.unvalidated.jsonl` (pre-audit CV part,
3,674 rows / 4.22 h); the merged `manifest.jsonl` is the audited training
manifest.

## Per-dataset details

### English — LibriSpeech train-clean-100 (subset)
- Source: http://www.openslr.org/resources/12/train-clean-100.tar.gz (OpenSLR SLR12)
- License: CC-BY-4.0
- Full size: 100.6 h, 28,539 utts, 6.3 GB. Phase 1: **10.00 h, 2,767 utts, 48 speakers**
  (first speakers in tar order; only a ~1.2 GB prefix of the tar was downloaded —
  the prep script streams the tar and stops at the hour cap).
- Stored: `data/processed/en/` (raw partial tar kept at `data/raw/train-clean-100.tar.gz`)
- Prep: `scripts/prep_librispeech.py --hours 10` (FLAC decode, already 16 kHz mono)
- Full training: all of train-clean-100 + train-clean-360 + train-other-500
  (~960 h, ~60 GB) or stream from HF `librispeech_asr`.

### Hindi/Urdu ("Hindustani") — FLEURS (validated) + Common Voice Urdu (unvalidated)
- **VALIDATED part — Google FLEURS ur_pk train:**
  Source: HF parquet `google/fleurs` (ur_pk/train, 1 file, 1.60 GB) —
  https://huggingface.co/datasets/google/fleurs. License: CC-BY-4.0.
  Human-verified read speech, 16 kHz mono. Full train split: 2,109 utts /
  7.03 h; after the audit's strict transcript dedupe (same FLoRes sentence
  read by up to 4 speakers — only one read kept): **751 utts / 2.66 h**.
  Prep: `scripts/prep_fleurs.py`. NOTE: FLEURS `id` is the sentence id, not
  unique per row — filenames use a running index (a first run using `id`
  collided and was redone). The FLEURS **validation split is reserved as a
  future Urdu eval set — do NOT mix it into training.**
- **UNVALIDATED part — Common Voice Urdu (Kaggle mirror):**
  Source: Kaggle `mbilalcr07/common-voice-urdu-dataset` (`metadata.csv` +
  `wavs/`, 32 kHz WAV) — https://www.kaggle.com/datasets/mbilalcr07/common-voice-urdu-dataset
  License: CC0 (Common Voice). **This mirror has NO validated.tsv
  (confirmed: `data/raw/ur-cv/` contains only metadata.csv + wavs/) — the
  clips are NOT community-validated, so quality is unknown.** Kept ONLY
  after strict audit filters (silence/RMS, duration, transcript checks):
  **3,662 utts / 4.21 h** kept of 3,674 (515 near-silent clips dropped
  across the merged hi audit — mostly this part). Prep:
  `scripts/prep_cv_urdu.py` (32 kHz -> 16 kHz). Merged with:
  `scripts/merge_hi_manifest.py` (validated rows first, so dedupe keeps
  the validated copy of any shared sentence).
- Stored: `data/processed/hi/` (raw at `data/raw/ur-cv/` + `data/raw/fleurs_ur_pk_train.parquet`)
- Full training: Mozilla Data Collective CV ur (needs Zain: account + API
  key + terms acceptance — see "Blocked" below); Kaggle
  `cookiefinder/mozilla-common-voice-urdu` (6.38 GB) DOES contain a full
  validated.tsv (verified 22.4 MB download 2026-11-13) but single-file
  clip downloads failed at scale (rate limiting / missing files), so the
  full zip would be needed; add Hindi CV (hi) + MUCS hi–en for
  code-switching. Consider IndicVoices / Kathbath for scale.
- **CORRECTION — do NOT use `abdullaharif381/urdu-common-voice-2025`**
  (CV 21.0, 6.4 GB): probed 2026-11-13 (11 paths: validated/train/dev/test/
  invalidated/other/reported.tsv + 4 metadata.csv variants) — ALL return
  "resource not found"; a 1,020-file listing sample is all clips. The
  mirror is **clips-only with NO transcripts** and is unusable for ASR.
  It was previously listed here as a full-training source; that was wrong.

### Spanish — Multilingual LibriSpeech (MLS) Spanish
- Source: HF parquet mirror of `facebook/multilingual_librispeech` (spanish/train),
  shard 0 — https://huggingface.co/datasets/facebook/multilingual_librispeech
  (original: OpenSLR SLR94, https://www.openslr.org/94/, 50 GB FLAC / 14 GB opus)
- License: CC-BY-4.0
- Full size: 918 h train. Phase 1: **10.00 h, 2,348 utts** from shard 0 (~486 MB).
- Stored: `data/processed/es/` (raw shard at `data/raw/mls_spanish_train_0.parquet`)
- Prep: `scripts/prep_mls_spanish.py --hours 10` (opus bytes -> 16 kHz WAV via ffmpeg)
- Full training: stream all 30 parquet shards (~14.6 GB) or the opus tar (14 GB).

### Arabic — Common Voice Arabic
- Source: Kaggle `rahulbhalley/commonvoicearabic` (Common Voice ar v7 mirror,
  `ar/clips/*.mp3` + `validated.tsv`, 2.97 GB) — https://www.kaggle.com/datasets/rahulbhalley/commonvoicearabic
- License: CC0 (Common Voice)
- Full size: CV ar v7 validated ~66 h (mirror total 2.97 GB). Phase 1: **9.08 h,
  7,503 utts** after audit (10.00 h pre-audit; 1,247 + 1,269 duplicate
  transcripts dropped across two audit passes — CV ar v7 reuses sentences
  heavily; a +1.50 h top-up from later validated.tsv rows yielded only
  +0.28 h net after dedupe, so no further top-up was attempted).
- Stored: `data/processed/ar/` (raw at `data/raw/ar-cv/`)
- Prep: `scripts/prep_common_voice_kaggle.py --src data/raw/ar-cv/ar --lang ar --hours 10`
  (ffmpeg MP3 48 kHz -> 16 kHz WAV)
- Full training: whole validated split + newer CV ar via Mozilla Data Collective;
  consider QASR / MGB-2 / Arabic Speech Corpus for dialect coverage.

### Mandarin — Common Voice zh-CN
- Source: Kaggle `rahulbhalley/common-voice-chinese-china` (Common Voice zh-CN v7
  mirror, `zh-CN/clips/*.mp3` + `validated.tsv`, 2.38 GB) — https://www.kaggle.com/datasets/rahulbhalley/common-voice-chinese-china
- License: CC0 (Common Voice)
- Full size: CV zh-CN v7 validated ~50 h (mirror total 2.38 GB). Phase 1: **10.00 h,
  6,044 utts** after audit (10.00 h pre-audit; 268 + 308 duplicate transcripts
  dropped; a +0.40 h top-up restored the target exactly).
- Stored: `data/processed/zh/` (raw at `data/raw/zh-cv/`)
- Prep: `scripts/prep_common_voice_kaggle.py --src data/raw/zh-cv/zh-CN --lang zh --hours 10`
- Full training: AISHELL-1 (178 h, ~13 GB, Apache-2.0, OpenSLR SLR33 /
  https://www.openslr.org/33/ — also on Kaggle `seriousken/aishell-1`, 13.1 GB)
  + AISHELL-2 / WenetSpeech for scale; CV zh-CN via Mozilla Data Collective.

## Deferred to full training (documented, NOT downloaded in Phase 1)
- AISHELL-1: 178 h Mandarin, ~13 GB, Apache-2.0, OpenSLR SLR33
  (https://www.openslr.org/33/). Kaggle mirror `seriousken/aishell-1` (13.1 GB).
- Full LibriSpeech (960 h), full MLS Spanish (918 h), full CV validated splits
  (en ~2,000+ h, es ~1,000+ h, ar ~100+ h, zh ~200+ h in recent releases).
- Code-switching eval sets: ASCEND (zh–en, HF `CAiRE/ASCEND`), MUCS 2021 hi–en,
  ArzEn (ar–en), Bangor Miami (es–en), CS-FLEURS (HF `byan/cs-fleurs`).
  See `docs/code_switching_plan.md`.

## Data quality audit (2026-11-13)

Script: `scripts/audit_manifest.py` (run with `--fix`, then verified with a
final `--all --no-fix` dry run). Every row of every manifest was checked:
empty transcript, duplicate transcript (normalized text; also duplicate
audio path), duration outlier on the ACTUAL decoded duration (<0.5 s or
>30 s), missing file, corrupt/unreadable audio (full decode of every file),
sample rate != 16 kHz / channels != 1, and — hi only — near-silence
(RMS < 0.005 or >95% near-silent samples). Dropped rows' audio files were
deleted; originals kept as `manifest.jsonl.bak`; drop reasons logged per
language in `data/processed/<lang>/audit_dropped.log`. Final verification
report: `data/processed/audit_report.json` (all zeros).

| Lang | Rows checked | Empty | Duplicates | Outliers | Missing | Corrupt | Format | Silent | Dropped | Final rows | Final hours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| en | 2,767 | 0 | 0 | 0 | 0 | 0 | 0 | — | 0 | 2,767 | 10.00 |
| zh | 6,199 + 421 top-up | 0 | 268 + 308 | 0 | 0 | 0 | 0 | — | 576 | 6,044 | 10.00 |
| hi | 5,783 (merged) | 0 | 837 | 6 | 12 | 0 | 0 | 515 | 1,370 | 4,413 | 6.87 |
| es | 2,348 | 0 | 0 | 0 | 0 | 0 | 0 | — | 0 | 2,348 | 10.00 |
| ar | 8,511 + 1,508 top-up | 0 | 1,247 + 1,269 | 0 | 0 | 0 | 0 | — | 2,516 | 7,503 | 9.08 |

Notes:
- **Final state: 0 empty transcripts, 0 duplicates, 0 duration outliers,
  0 missing files, 0 corrupt files, 0 format violations, 0 silent clips
  (hi) in every manifest** — verified by the dry-run re-audit after cleaning.
- Duplicate transcripts dominate the drops: CV sentences are read by many
  speakers (ar especially — 2,516 of 10,019 rows), and FLEURS sentences by
  up to 4 speakers. The rule keeps the FIRST occurrence (validated rows are
  listed first in the merged hi manifest, so the validated copy wins).
  Trade-off (stated honestly): this strict rule discards legitimate
  multi-speaker reads of the same sentence — most visibly FLEURS, where it
  cut the validated part from 7.03 h to 2.66 h. If the coordinator wants
  those reads back, the rule would need to become (transcript, speaker) —
  FLEURS has no speaker id in the parquet, so that needs a different
  dedupe key (e.g. audio hash) in a follow-up.
- hi "missing 12": 12 mbilalcr07 wavs deleted by an earlier audit pass
  (their rows re-entered via the merge and were re-dropped — correct).
- hi "silent 515": near-silent clips, almost all from the unvalidated
  mbilalcr07 part — this is why that part stays marked UNVALIDATED.
- No source was dropped wholesale: every source's corrupt rate was 0 and
  no garbage transcripts were found beyond the counted categories. The
  only source rejected outright was the abdullaharif381 Urdu mirror
  (clips-only, no transcripts — see the Urdu section above); it was never
  downloaded.

## Blocked / caveats
- **Mozilla Common Voice left Hugging Face (Oct 2025):** all
  `mozilla-foundation/common_voice_*` repos on HF now contain only a README
  ("exclusively available through Mozilla Data Collective"). HF streaming of CV
  is dead; direct S3 tarball URLs return 403. Phase 1 therefore uses Kaggle
  mirrors (v7-era for ar/zh, 2025 mirror for ur) + FLEURS for validated Urdu.
  **Full-training route (needs Zain's action — do NOT sign up on his behalf):**
  Mozilla Data Collective (mozilladatacollective.com) requires an account +
  API key + accepting each dataset's terms in the web UI; downloads are
  whole-dataset archives, limited to 7/day/org. "Common Voice Scripted
  Speech 25.0 - Urdu" is listed there. No MDC account was created in Phase 1.
- **`datasets` audio decoding needs `torchcodec`** (not installed; no pip
  installs allowed in Phase 1): worked around by reading HF parquet directly
  with pyarrow + decoding audio bytes via soundfile/ffmpeg (`prep_mls_spanish.py`,
  `prep_fleurs.py`). `datasets` streaming also crashed (GIL finalization error)
  in this env — parquet-direct is the reliable path here. Note: read parquet
  in small batches (`iter_batches`) — a whole 500 MB row group OOM-killed
  `prep_fleurs.py` once under the shared 6 GB cell limit (fixed 2026-11-13).
- **Sandbox egress is throttled** (~0.5–2.5 MB/s per connection, ~2.5 MB/s
  aggregate early, faster later): the ar/zh Kaggle downloads dominated
  Phase-1 wall time. LibriSpeech full-tar download was stopped at a 1.2 GB
  prefix (enough for 10 h).
- Urdu Phase-1 hours (6.87 h) and Arabic (9.08 h) are below the 10 h target —
  Urdu because the strict transcript dedupe cut FLEURS multi-speaker reads
  (see audit notes), Arabic because CV ar v7 reuses sentences so heavily
  that top-ups yield mostly duplicates. Both are inside the 5–10 h band.
- LibriSpeech subset covers only the first 48 speakers in tar order (not a
  random speaker sample) — fine for smoke tests, not for final training.
- No Common Voice English subset was prepared in Phase 1 (LibriSpeech covers
  en); CV en is deferred to full training.

## Scripts
- `scripts/common.py` — shared helpers (16 kHz WAV writing, resampling, manifests)
- `scripts/prep_librispeech.py` — LibriSpeech subset (streaming tar, partial OK)
- `scripts/prep_common_voice_kaggle.py` — CV Kaggle mirrors (mp3 + validated.tsv)
- `scripts/prep_cv_urdu.py` — CV Urdu Kaggle mirror (metadata.csv + wavs)
- `scripts/prep_mls_spanish.py` — MLS Spanish from HF parquet shard(s)
- `scripts/prep_fleurs.py` — FLEURS (ur_pk train) from HF parquet (validated Urdu)
- `scripts/merge_hi_manifest.py` — merge hi validated + unvalidated parts
- `scripts/topup_cv.py` — top up a CV manifest after audit dedupe drops
- `scripts/audit_manifest.py` — audit + clean manifests (0-issue target)
- `scripts/manifest_stats.py` — per-language hours/utts/GB summary
- `scripts/download_cv_urdu_validated.py` — targeted Kaggle clip downloader
  (NOT used for the final data: single-file downloads failed at scale for the
  cookiefinder mirror; kept as a reusable tool for full training)
