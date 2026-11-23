# Code-Switching: Public Corpora & Synthetic-Plan (Phase 1 research)

Scope: what exists for our 5 languages (en / zh / hi / es / ar), and how to get
code-switched (CS) training data WITHOUT a real CS corpus — by splicing our
monolingual segments. **Plan only — no implementation in Phase 1.**

## 1. Public code-switched speech corpora

| Corpus | Pair(s) | Hours | Speech | Access / License | Notes |
|---|---|---|---|---|---|
| SEAME | zh–en | ~30 h CS (192 h total incl. monolingual) | spontaneous conversation, Singapore/Malaysia | **Paid** — LDC (LDC2015S...); membership/fee required | Most-cited CS corpus (~24% of CS-ASR papers). Word-level language tags. Not freely downloadable. |
| ASCEND | zh–en | 10.62 h, 12.3k utts, 23 speakers | spontaneous multi-turn dialogue (Hong Kong) | **Free** — HF `CAiRE/ASCEND` | Best free zh–en eval set. ~23% of utts mixed; train 8.78 h / val 0.92 / test 0.92. Baseline CER 22.7% (wav2vec 2.0). |
| CS-Dialogue | zh–en | 104 h, 200 speakers | spontaneous dialogue | Free for academic use (arXiv:2501.12122) | Largest free spontaneous zh–en set. Check repo availability before full training. |
| TALCS | zh–en | 587 h | online teaching | Public (per CS-Dialogue table) | Read-ish / teacher speech; domain is classroom English teaching. |
| ASRU 2019 | zh–en | 740 h total (240 h CS + 500 h zh) | read | Challenge data; availability unclear | Read speech, less natural for CS. |
| MUCS 2021 (Subtask-2) | hi–en | ~90 h train + 5.2 h test (+6.2 h blindtest) | Spoken-Tutorial lectures | Free — challenge release (INTERSPEECH 2021) | **Key hi–en set.** ~50–55% utts contain a switch; technical-lecture domain; Devanagari+Roman mixed transcripts. |
| ArzEn / ArzEn-ST | ar–en (Egyptian Arabic) | ~12 h | spontaneous conversation | Free for research (WANLP 2022) | Small; Egyptian dialect only. |
| ESCWA | ar–en | ~4.8 h (5.8k utts, mined from QASR) | broadcast / meetings | Research use | Small; used as eval in adapter papers. |
| Bangor Miami | es–en | ~35 h | spontaneous conversation | Free — TalkBank / BANGORTALK | **Key es–en set.** Miami Cuban-American speakers; CHAT transcripts need conversion. |
| CS-FLEURS | 113 pairs incl. all 5 of ours × en | 294 h total; 128 h train (16 X–en pairs, TTS) | read (real voices) + TTS (XTTS-v2 / MMS) | Free — HF `byan/cs-fleurs` | **Best coverage for us**: every pair we need as test sets; 128 h TTS train set across 16 X–en pairs. Caveat: no spontaneous CS — read/TTS only. |
| CS-YODAS | 7 matrix langs incl. ar, zh, hi | 313 h | in-the-wild YouTube (spontaneous) | CC licence — HF `byan/cs-yodas` | Mined, human-validated sample; precision ~70–83% per language. Real spontaneous CS. |
| SwitchLingua | 12 langs incl. ar, hi, zh, es | 80.2 h audio, 420k text samples | LLM-scripted, recorded by 174 bilingual speakers | Gated HF `Shelton1013/SwitchLingua_audio` (accept terms) | Scripted, not spontaneous; covers all our pairs. |
| DOTA-ME-CS | zh–en | 18.54 h, 9.3k recs, 34 speakers | read | Free — github.com/zifanwei/asr-code-switch | Small, read speech. |

**Reality check (2025 systematic review, arXiv:2507.07741):** ~76% of CS-ASR
papers cover just three pairs — zh–en (~55%), hi–en (~11%), ar–en. Spontaneous
CS audio is scarce everywhere except zh–en; most other pairs have 2–15 h.
**For our 5-language model, real CS corpora can only supply eval sets and a
small fine-tune pool — the bulk of CS training data must be synthetic.**

## 2. Synthetic code-switching plan (splicing monolingual segments)

Goal: generate CS utterances from our existing monolingual pools (LibriSpeech
en, CV ar/zh/ur, MLS es) so the streaming transducer learns to switch
languages mid-utterance without ever seeing real CS speech.

### 2.1 What to build (Phase 2, ~1–2 days of work)
1. **Segment pool.** From each language's Phase-1/full manifest, cut audio
   into word- or phrase-level segments. Word boundaries: use the model's own
   CTC alignment after a monolingual warm-up epoch, or forced alignment with a
   small external aligner; fallback = fixed 0.8–2.0 s windows on silence
   boundaries (energy-based VAD). Keep per-segment (audio, text, lang,
   speaker-id, mean pitch/energy).
2. **Splice recipe.** For a CS utterance: pick a matrix language (60% the
   utterance's dominant language) and 1–2 embedded-language segments.
   Switch points: phrase boundaries first (easiest, most natural), then
   single-word insertions (nouns/numbers/names — the most common real CS
   pattern). Join with 30–80 ms crossfades to avoid clicks; normalise RMS
   per segment to the utterance mean so loudness doesn't leak the boundary.
3. **Speaker consistency.** Prefer same-speaker splices where the pool allows
   (MLS/LibriSpeech have speaker IDs); cross-speaker splices are acceptable
   for embedded single words (real CS speakers change voice quality little
   across languages, but a full voice change mid-sentence is a giveaway —
   cap cross-speaker splices at ~30% of synthetic CS).
4. **Transcript.** Concatenate segment texts with the language switch marked
   only by the characters themselves (no explicit tags — the model must learn
   the switch from acoustics + script). Keep the original scripts
   (Latin / Han / Devanagari / Urdu / Arabic).
5. **Mixing ratio.** Synthetic CS = 10–15% of total training utterances in
   the final epochs only (monolingual first, CS as a late-stage mix-in, so
   the base languages are stable before switching is introduced). Pairs
   weighted by expected use: hi–en, zh–en, ar–en, es–en first; X–X pairs
   (e.g. hi–ar) only if time allows.
6. **Validation.** Hold out real CS eval sets — ASCEND test (zh–en),
   MUCS test (hi–en), ArzEn (ar–en), Bangor Miami (es–en), CS-FLEURS test
   (all pairs) — and report Mixed Error Rate (MER) per pair. Synthetic CS
   must improve MER on these WITHOUT regressing monolingual WER/CER by
   >0.5 abs. If it regresses, lower the CS ratio or restrict to phrase
   boundaries.

### 2.2 Known limits (be honest about them)
- Spliced CS lacks the phonetic blending of real CS (accent carry-over,
  shared prosody); it teaches the *switch*, not the *accent*.
- Word-level splices from read speech sound stitched; phrase-level splices
  are the safer default.
- Synthetic CS is a bridge, not a replacement: the final model should still
  see the small real CS sets (ASCEND, MUCS, ArzEn, Miami) in the last
  fine-tune pass if licensing allows.

### 2.3 Data needed (nothing to download in Phase 1)
- Segment pools: reuse full-training monolingual manifests (no new data).
- Eval sets to fetch in Phase 2: ASCEND (~1 GB, HF), MUCS hi–en (~10 GB?),
  ArzEn (~1 GB), Bangor Miami (~2 GB), CS-FLEURS test subsets (HF, stream
  only our 4 pairs). Total ≈ 5–15 GB — budget it in the full-training plan.

## Sources
- Lyu et al. 2010 (SEAME, Interspeech); Lovenia et al. 2022 (ASCEND, LREC /
  arXiv:2112.06223); Diwan et al. 2021 (MUCS, Interspeech); Hamed et al. 2022
  (ArzEn-ST, WANLP); Li et al. 2025 (CS-Dialogue, arXiv:2501.12122);
  Yan et al. 2025 (CS-FLEURS, Interspeech 2025, HF `byan/cs-fleurs`);
  Yan et al. 2026 (CS-YODAS, HF `byan/cs-yodas`); Xie et al. 2025
  (SwitchLingua, NeurIPS 2025, arXiv:2506.00087); Agro et al. 2025
  (systematic review, arXiv:2507.07741); DOTA-ME-CS (arXiv:2501.12122v3).
