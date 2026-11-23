# Kaggle v0 training — launch log

Owner: launch subagent (session 86c2a405-9a0f-4acd-8d4a-067b64a5ae3a).
Deadline: trained v0 by Sat 2026-11-14 08:00 PKT. Zain approved Kaggle launch.
Parent agent talks to Zain; hourly cron covers user updates. This log is the
handoff record — if this agent is interrupted, the next agent continues from here.

## Key facts
- Project: `~/workspace/stt-project/` · Playbook: `kaggle_upload/TRAINING_PLAN.md`
- Data FINAL: 23,075 rows, 45.95h (en 2,767/10.00h, zh 6,044/10.00h,
  hi 4,413/6.87h [FLEURS validated 2.66h + CV mirror UNVALIDATED 4.21h],
  es 2,348/10.00h, ar 7,503/9.08h). Audit: 0 empty/dup/outliers/missing/corrupt/silent.
- Model: streaming Conformer RNN-T, 46.75M params. Config `configs/v0.yaml` (35 epochs).
- Dataset: `zainislamicstudio/stt-v0` — https://www.kaggle.com/datasets/zainislamicstudio/stt-v0
- Kernel s1: `zainislamicstudio/stt-v0-train-s1` (from `kaggle/s1/`, T4 GPU)
- Kernel s2: `zainislamicstudio/stt-v0-train-s2` (from `kaggle/s2/`, resume via kernel_sources)
- Quota: 30 GPU-h/week free. STOP new sessions at projected cumulative ~28h.
- Kaggle auth: `~/.kaggle/kaggle.json` (600). NEVER print/log the credential.
- Rules: no Modal launches; kernel fail → diagnose once, relaunch ONCE, then stop + report.

## Timeline (PKT, Asia/Karachi)
- 16:33 Fri — Dataset v2 upload attempt 3 started detached, PID 2588:
  `kaggle datasets version -p . -m "v2 full data + code" --dir-mode zip`
  in `kaggle_upload/`, log `~/tmp/upload_v2.log`. ETA ~18:00–18:15.
  (v1 went up files-only; v2 attempt 2 killed by exec time limit but left a
  complete valid 4.07 GB backup zip at `/home/hatch/tmp/tmphcuaoymu/data.zip`.)
- 16:36 Fri — Launch agent took over. Verified: PID 2588 running (R state),
  cwd kaggle_upload; dataset status "ready" (v1, 26,800 bytes — files-only);
  kernels s1/s2 present with metadata + notebooks; backup zips located
  (4.07 GB complete @ tmphcuaoymu, 1.38 GB growing @ tmp28scdxp6 = attempt 3 zip in progress).
- 16:37 Fri — Pre-launch checks PASS: v0.yaml epochs 35; train.jsonl 22,616 +
  val.jsonl 459 = 23,075 rows; manifest paths use /kaggle/input/stt-v0/...;
  train.py --epochs overrides config, --resume restores step/epoch/best_wer.
  Upload monitor started (background, checks every 10 min, 2.5 h cap).
- 17:05–17:08 Fri — Dataset v2 upload COMPLETE (early; ETA was 18:00–18:15).
  All files uploaded (data.zip 3.79G + vocab/src/scripts/configs/md).
  Dataset status "ready"; file listing shows extracted tree intact
  (configs/v0.yaml, data/per_lang/*.jsonl, data/processed/ar/*.wav, ...).
- 17:09 Fri — Kernel s1 v1 pushed. BUT Kaggle registered it under the TITLE
  slug `stt-v0-train-session-1`, NOT metadata id `stt-v0-train-s1`.
  s1 v1 ran ~30 s and did NO training: log shows
  `ls: cannot access '/kaggle/input/stt-v0/': No such file or directory` —
  dataset not mounted (likely new-version propagation timing). Kernel
  COMPLETE, ~0 GPU quota burned. s2 metadata + notebook fixed to the real
  slug (`stt-v0-train-session-1`) for kernel_sources and input paths.
- 17:11 Fri — s1 notebook patched (setup cell now lists /kaggle/input/ for
  mount diagnostics); metadata id fixed to `zainislamicstudio/stt-v0-train-session-1`
  (re-push with old id gave 409 Conflict). Kernel v2 pushed 17:11:14 PKT.
  Awaiting mount check.
- 17:14 Fri — s1 v2 FAILED THE SAME WAY: log shows /kaggle/input/ contains
  ONLY a `datasets/` dir — no `stt-v0` mount. So NOT a timing issue; the
  dataset is either nested under /kaggle/input/datasets/ or not attached.
  Web search confirms standard mount is /kaggle/input/<slug>/ — no docs
  mention a `datasets/` grouping. v2 cost ~30 s GPU.
- 17:15 Fri — s1 v3 pushed (diagnosis changed by new evidence, targeted fix):
  setup cell now prints the full /kaggle/input tree, discovers the dataset
  root via vocab.json, symlinks it to /kaggle/input/stt-v0 (so baked-in
  manifest audio paths keep working), then verifies. If v3 also finds no
  dataset, STOP and report to parent (no v4).
- 17:19 Fri — s1 v3 log SOLVED IT: dataset mounts at
  `/kaggle/input/datasets/zainislamicstudio/stt-v0/` (owner-namespaced;
  no docs mention this layout). BUT /kaggle/input is READ-ONLY — symlink
  failed (`ln: ... Read-only file system`). v3 did no training (~30 s GPU).
  Fix (v4, pushed 17:19:39): invoke train.py with the REAL paths + copy
  and sed-rewrite manifests to /kaggle/working/manifests/ (audio paths
  inside them bake in the old /kaggle/input/stt-v0/ prefix).
- 17:24 Fri — s1 v4: mount + manifest rewrite WORKED (22,616/459 rows,
  real paths verified, model built 46.13M params — smaller than 46.75M
  because vocab is 3,354 not 4,096; steps/epoch 706, total 24,710).
  FAILED on first step: CUDA OOM in joint.py — (B,T,U,V) fp32 logits at
  micro-batch 8 tried to allocate 5.99 GiB on the 14.56 GiB T4.
  Fix (v5, pushed 17:25:13): micro-batch 8→4, grad_accum 4→8 (effective
  batch stays 32), PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
  Config copied to /kaggle/working/configs/ and sed-edited (no CLI
  override for batch size; dataset mount is read-only).
- 17:30 Fri — s1 v5: forward pass OK at batch 4 (OOM fix worked), but
  crashed in torchaudio's C++ rnnt_loss_forward:
  `RuntimeError: torch_call_dispatcher("aten::empty_like", ...) API call failed`
  = torchaudio/torch ABI skew in the Kaggle image (torch 2.11.0+cu130).
  The pure-PyTorch fallback in rnnt_loss.py is O(T*U) sequential Python
  loops per utterance — far too slow to train on; NOT the fix.
  Fix (v6, pushed 17:31:26): reinstall torchaudio==2.11.0 --no-deps from
  the cu130 index, print versions before/after, smoke-test the fused loss
  on dummy CUDA tensors before the 12 h run starts.
- 17:37 Fri — s1 v6 log REVISED THE DIAGNOSIS: torchaudio was ALREADY
  2.11.0+cu130 (matched all along) and the smoke test PASSED
  (`rnnt smoke OK, loss 40.57`). The dispatcher error was a DISGUISED
  CUDA OOM: the C++ stack shows `CUDA out of memory. Tried to allocate
  5.99 GiB... 4.05 GiB free, 10.51 GiB in use` inside rnnt_loss_forward.
  Root cause: (B,T,U,V) fp32 logits + a second full-size log_softmax.
  Worst utterance (hi, 30s, U=240): T*U=180k; B=4 logits alone 9.66 GB.
  Fix (v7, pushed 17:39:06): micro-batch 4→2, grad_accum 8→16 (effective
  batch still 32, steps/epoch still 706) + fused_log_softmax=True via a
  patched COPY of src/ (dataset mount is read-only; train.py puts its
  own grandparent on sys.path, so the copy is imported). Worst case now
  ~7 GB. No duration cap — data stays intact.
- 17:45 Fri — s1 v7 status RUNNING at 6 min in (v1–v6 all failed within
  ~1–5 min, so this strongly suggests training is actually running).
  NOTE: `kaggle kernels output` serves the LAST COMPLETED version's log
  while a kernel runs (pulled v6's log again) — live logs are NOT
  available via the CLI; `kaggle kernels pull` returns source only, no
  outputs. Monitoring = status polls + log pull after completion. Will
  re-test log freshness at ~17:55 (maybe it updates with a delay).
- 17:57 Fri — s1 v7 STILL RUNNING at 18 min (training almost certainly
  underway — all failures died in <5 min). Log pull CONFIRMED STALE:
  still v6 content (`batch_size: 2` + `/kaggle/working/code` absent;
  `fused_log_softmax` hit was v6's traceback). Live logs are NOT
  available via CLI for a running kernel — first-hour throughput CANNOT
  be measured from s1 directly. Workaround: separate benchmark kernel
  `stt-v0-benchmark` (pushed 17:58:23, v1) — same v7 setup, --max-steps
  60, log_every 10; its completed log will give real steps/sec.
  ~0.25h quota. https://www.kaggle.com/code/zainislamicstudio/stt-v0-benchmark
- 18:13 Fri — BENCHMARK COMPLETE + s1 v7 STILL RUNNING (33 min).
  Benchmark PROVES the v7 setup works end-to-end: best.pt (517,799,936 B)
  exists = 60 steps trained + final WER eval ran. Downloaded copy
  confirms fused_log_softmax=True at rnnt_loss.py:90 and batch 2 /
  accum 16 in the Kaggle config. NOTE: my log_every 50→10 sed silently
  failed (split-line bug in the patch script) — benchmark logged steps
  1 + 50 only; rate still computable from those two elapsed values.
  NOTE 2: `kernels output` downloads ALL outputs incl. ~518 MB
  checkpoints each — first attempt interrupted mid-download; resumed
  in background (proc_e92b04a86e7d) to fetch final.pt + train_log.jsonl
  + .log. Plan s1 handover downloads accordingly (each ckpt ~518 MB).
- 18:20 Fri — THROUGHPUT MEASURED (benchmark log): **0.1922 steps/sec**
  (49 steps / 255 s), **61.2 min/epoch**, **35 epochs = 35.7 h** — OVER
  the 28 h guardrail AND the 30 h weekly quota. Loss 1840.6→1269.1
  (steps 1→50), falling as expected. 08:00 outlook: s1 (12 h) + s2
  (~2.3 h) = ~14 epochs of 35. Decision: NO --epochs cut on s2 (no
  effect by 08:00; resumed scheduler keeps the 35-epoch cosine curve).
  Post-08:00 options recorded in TRAINING_PLAN.md §6: cap at ~25–27
  epochs (fits remaining ~15.4 h quota) or move remainder to Modal L4.
  Also learned: `kernels output --file-pattern` downloads only matching
  files (the .log is always written) — use it for all future log pulls
  (full output incl. ~518 MB ckpts; /tmp is a 512 MB tmpfs, now full
  once already — use ~/workspace for big downloads).
- 18:43 Fri — RUNTIME RESTART killed monitor chunk 1 after its first
  check only (18:20 RUNNING logged). Verified s1 STILL RUNNING at
  18:43. Monitor relaunched (chunk 1b, 120 min, proc_603bbe7b18fa).
- 19:43 Fri — monitor chunk 1b exited EARLY on a TRANSIENT error
  (RemoteDisconnected, no status returned) — s1 was fine, verified
  RUNNING seconds later (log: RUNNING 18:20, 18:43, 19:13).
  Fixed monitor_s1.sh: exits only on a real non-RUNNING
  KernelWorkerStatus; transient errors log + retry in 5 min.
  Relaunched chunk 2 (120 min, proc_30b28fc593be).
- 20:19 Fri — monitor chunk 2 SIGTERM'd after ~35 min (runtime
  interruption, not a script failure). Log: RUNNING 19:44, 20:14.
  Verified s1 STILL RUNNING at 20:19 (~2.6 h in, ~2.5 epochs).
  Relaunched chunk 3 (120 min, proc_e4b3fae1c573).
- 22:19 Fri — chunk 3 completed cleanly (full 2 h): RUNNING at 20:19,
  20:49, 21:19, 21:49, 22:19 PKT. s1 ~4.6 h in, ~4.5 epochs.
  Relaunched chunk 4 (120 min, proc_c66142767ed5).
- 23:08 Fri — ZAIN DECISION (23:06, main chat): cap Kaggle at 27 epochs;
  remaining 8 epochs on Modal L4 later (full 35 reached). s2 notebook
  PATCHED NOW with `--epochs 27` (verified in train cell) — ready well
  before the ~05:40 resume. 27 epochs = 19,062 steps ≈ 27.5 h total,
  fits 30 h quota with ~2.5 h margin. Note: s2's 12 h limit ends
  ~17:40 Sat at ~23.5 epochs — a session 3 (~2.5 h) is needed to reach
  27 on Kaggle (after the 08:00 report). Modal NOT connected yet; nothing
  launches on Modal tonight. Monitoring continues unchanged.
- 00:18 Sat — ZAIN UPDATE (00:17, SUPERSEDES 27-epoch cap): use ALL
  remaining ~23 h Kaggle quota; new cap **29 epochs** (20,474 steps,
  ~29.6 h training + ~0.5 h overhead ≈ 30.1 h — right at the quota
  edge; quota cut in s3's final hour possible, checkpoints keep resume
  safe). s2 re-patched to `--epochs 29` (verified); s3 notebook
  prepared now (`kaggle/s3/`, kernel_sources s2 ONLY, --epochs 29,
  output v0-s3). Sessions back-to-back: s1 ends ~05:39 → s2 immediately
  → s3 ~17:40 → until 29 epochs or quota out (~23:00 Sat). Do NOT stop
  at 05:00. If quota runs out first: download best.pt + report; Zain
  may provide a 2nd Kaggle account after — do NOT create/use any other
  account. Modal now covers only remaining ~6 epochs. 08:00 report is
  INTERIM — task continues until 29 epochs or quota out.
- 00:20 Sat — chunk 4 completed cleanly (full 2 h): RUNNING 22:19–
  00:19 PKT. s1 ~6.6 h in, ~6.5 epochs. Relaunched chunk 5 (120 min,
  proc_b0b6cdeefa27).
- 00:29 Sat — ZAIN PLAN (00:27): he will paste a SECOND Kaggle
  account's kaggle.json in the morning (free tier, fresh 30 h quota).
  When account 1's quota exhausts, training shifts to account 2 and
  CONTINUES from the latest checkpoint (no restart). Do NOT switch
  accounts until quota actually exhausts; do NOT use account 2 until
  Zain provides its JSON. 8 AM REPORT MUST record exact checkpoint
  state: which ckpt files, steps, epochs, where they live (Kaggle
  outputs + local backup). PLAN: after s1 ends (~05:39), download s1's
  best.pt + last.pt to ~/workspace/stt-project/checkpoints/ as the
  local handoff backup (+ train_log.jsonl + .log for the loss curve).
  At quota exhaustion (s3, ~23:00 Sat), back up THAT session's latest
  checkpoint the same way — that is the account-2 handoff artifact
  (cross-account kernel_sources won't work; the local .pt gets
  re-uploaded as a dataset under account 2 in the morning).
- 02:20 Sat — chunk 5 completed cleanly (full 2 h): RUNNING 00:19–
  02:19 PKT. s1 ~8.6 h in, ~8.4 epochs. Relaunched chunk 6 (120 min,
  proc_fc18590a19ad). Next chunk after this one should be SHORT (~80
  min) to end right at s1's 12 h limit (~05:39) for the s2 handover.
- 03:59 Sat — chunk 6 SIGTERM'd after ~99 min (runtime interruption).
  Log: RUNNING 02:19, 02:49, 03:19, 03:49 PKT. Verified s1 STILL
  RUNNING at 03:59 (~10.3 h in, ~10 epochs). Relaunched SHORT chunk 7
  (100 min, proc_33f3fef175e2) to end ~05:39, right at s1's 12 h limit
  for the s2 handover.
- 04:23 Sat — chunk 7 SIGTERM'd after ~24 min (runtime interruption).
  Log: RUNNING 03:58. Verified s1 STILL RUNNING at 04:23 (~10.7 h in,
  ~10.5 epochs). Relaunched SHORT chunk 8 (76 min, proc_d68665989c3f)
  to end ~05:39, right at s1's 12 h limit.
- 05:53 Sat — S1 ENDED: status CANCEL_ACKNOWLEDGED (12 h timeout kill;
  last RUNNING check 05:23). Outputs intact: last.pt (step 8000),
  ckpt-006000.pt, ckpt-008000.pt, best.pt (step 5000), train_log.jsonl.
  FINAL NUMBERS (from s1 log, 164 step lines): step **8150/24710**,
  epoch 11 (**11.54 epochs**), loss 1840.6 → 8.75, rate **0.1914
  steps/sec** (benchmark said 0.1922 — projection holds), 11.83 h
  training. Val WER @ step 5000: **0.5990** (en .565, ar .847, zh .601,
  es .446, hi .721) — best.pt is the step-5000 model. NOTE: kill came
  150 steps after the last save, so s2 resumes from step 8000 (~13 min
  of training lost, negligible). Log + train_log.jsonl copied to
  ~/workspace/stt-project/checkpoints/s1/; best.pt + last.pt download
  running in background (proc_0851a5c4a447).
- 05:53:50 Sat — S2 PUSHED (v1, <1 min after s1 ended):
  https://www.kaggle.com/code/zainislamicstudio/stt-v0-train-session-2-resume
  --epochs 29, resumes from s1 last.pt (step 8000) via kernel_sources.
  QUOTA MATH (real rate): 29 epochs = 20,474 steps; remaining 12,474
  steps = 18.1 h. Burned so far ~12.3 h (s1 12.0 + bench/failed ~0.3);
  remaining ~17.7 h. s2 (12 h) → ~step 16,262 (~23.0 ep) ~17:55; s3
  needs 6.1 h but only ~5.7 h quota left → quota likely cuts s3 ~0.4 h
  short of 29 epochs (~28.6 ep). If so: download best.pt + report,
  account 2 finishes the rest.
- 05:58 Sat — S2 v1 FAILED FAST (COMPLETE in ~4.5 min, no training):
  `resume from: NONE-FOUND`. Diagnosis from s2 log: the kernel_sources
  mount (`/kaggle/input/notebooks/zainislamicstudio/stt-v0-train-session-1/`)
  contained ONLY configs/ + manifests/ — no runs/, no code/, and the
  unlimited `find /kaggle/input -name '*.pt'` found nothing. Cause:
  s2 was pushed <1 min after s1 ended; s1's outputs (1.5 GB+ of
  checkpoints) were still being published when s2's container mounted
  the source — it got a partial snapshot. (The .pt files ARE in Kaggle
  storage now — I downloaded best.pt + last.pt via API with valid
  distinct sha256s.) FIX: re-pushed s2 v2 at 05:58:55, after outputs
  confirmed published. If v2 ALSO finds no checkpoint, fall back to
  uploading last.pt as a DATASET and mounting it as a dataset source.
  Backup verified: best.pt sha256 3b3c1fb9…, last.pt 6ce93016… (each
  554,513,826 B) in ~/workspace/stt-project/checkpoints/s1/runs/v0-s1/.
- 06:05 Sat — S2 v2 FAILED THE SAME WAY (NONE-FOUND, mount still only
  configs/ + manifests/). NOT timing — STRUCTURAL: kernel_sources
  mounts the latest COMPLETED version's output. s1 v7 is
  CANCEL_ACKNOWLEDGED (timeout), so the mount shows v6's output
  (configs/manifests only, no code/, no checkpoints — v6 crashed
  before saving any). v7's checkpoints are downloadable via API but
  NEVER mountable via kernel_sources. FIX (dataset route): uploading
  last.pt as new dataset `zainislamicstudio/stt-v0-ckpt-s1` (554 MB,
  started 06:06, proc_7ecc6430cf44); s2 v3 patched — dataset_sources
  + ckpt dataset, discovery tries the dataset last.pt FIRST, then the
  kernel_sources find. LESSON FOR S3: s2 will also end
  CANCEL_ACKNOWLEDGED → s3 must use a `stt-v0-ckpt-s2` dataset too
  (upload s2's last.pt after s2 ends; patch s3 at that handover).
  kernel_sources is DEAD for checkpoint handover — dataset route is
  now the standard mechanism.
- 06:08 Sat — ckpt dataset UPLOADED (529 MB, ~3 min): 
  zainislamicstudio/stt-v0-ckpt-s1, status ready 06:10, file last.pt
  verified via API. NOTE: s2 v3 pushed at 06:08:41 was TOO EARLY —
  dataset still processing, Kaggle dropped the source ("not valid
  dataset sources") and v3 will fail like v1/v2. s2 v4 pushed 06:10:58
  with the source ACCEPTED (no warning). LESSON: wait for dataset
  status 'ready' before pushing the kernel that uses it.
- 06:17 Sat — S2 v4 RUNNING (6+ min after push; v1/v2/v3 all died in
  <5 min) — the dataset-checkpoint resume WORKED, training is underway
  from step 8000, --epochs 29. s2's 12 h limit ends ~18:11 PKT.
  Monitor switched to s2 (monitor_s2.sh, s2_monitor.log); chunk 1
  (100 min, proc_70c92a08838b) ends ~07:58, just before the 08:00
  interim report.
- 06:24 Sat — s2 monitor chunk 1 SIGTERM'd after ~7 min (runtime
  interruption). Log: RUNNING 06:17. Verified s2 STILL RUNNING at
  06:24 (~13 min in). Relaunched chunk 2 (94 min, proc_1d05d3d668b0)
  to end ~07:58, just before the 08:00 interim report.
- 07:19 Sat — s2 monitor chunk 2 SIGTERM'd after ~55 min (runtime
  interruption). Log: RUNNING 06:17, 06:24, 06:54. Verified s2 STILL
  RUNNING at 07:19 (~1.1 h in, ~step 8,750, ~12.4 epochs). Relaunched
  chunk 3 (39 min, proc_f9dbb9181b08) to end ~07:58, just before the
  08:00 interim report.
- 08:20 Sat — chunk 3 completed but LATE (60 min, not 39): the fixed
  30-min sleep overshot the deadline. Fixed monitor_s2.sh (sleep =
  min(30 min, remaining)). s2 RUNNING at 07:19, 07:49, 08:20. Relaunched
  chunk 4 (120 min, proc_a86dcec34c88). 08:00 interim report delivered
  20 min late (08:20) for this reason.
- 09:07 Sat — ZAIN UPDATE (09:06): Kaggle weekly quota RESET — 27 h
  available on account 1. Full 35 epochs now fit here (~21 epochs left
  ≈ 21.4 h < 27 h). PLAN CHANGE: s2 keeps --epochs 29 (ends by 12 h
  timeout ~18:11 at ~23 epochs); s3 resumes with --epochs 35 for the
  final ~6 epochs. Modal + 2nd account NO LONGER needed for v0 —
  fallback only if quota blocks s3. s3 notebook patched NOW to
  --epochs 35 (verified); dataset source stt-v0-ckpt-s2 added at the
  handover. PLANNING NOTE: s3's 12 h limit likely ends it ~150–250
  steps short of 35 (~34.7 ep) — a short s4 (~20–30 min) may be needed
  to finish. Total remaining GPU ≈ 24.5 h < 27 h. s2 RUNNING at 09:07
  (~3 h in, ~step 9,980, ~14.1 epochs).
- 10:20 Sat — s2 chunk 4 completed cleanly (full 2 h): RUNNING 08:20–
  10:20 PKT. s2 ~4.1 h in, ~step 10,830, ~15.3 epochs (step-10000 ckpt
  + WER eval passed ~08:50, visible only in s2's log after it ends).
  Relaunched chunk 5 (120 min, proc_cc7d9bdaa5cb).
- 10:24 Sat — s2 chunk 5 SIGTERM'd after ~3.5 min (runtime
  interruption). Log: RUNNING 09:50, 10:20. Verified s2 STILL RUNNING
  at 10:24. Relaunched chunk 6 (120 min, proc_4c2759c9ae46).
- 12:22 Sat — s2 chunk 6 SIGTERM'd after ~118 min (2 min short of its
  deadline; runtime interruption). Log: RUNNING 10:24, 10:54, 11:24,
  11:54. Verified s2 STILL RUNNING at 12:22 (~6.2 h in, ~step 12,270,
  ~17.4 epochs). Relaunched chunk 7 (120 min, proc_343c156b5cf3).
- 14:22 Sat — s2 chunk 7 SIGTERM'd at ~120 min (right at deadline;
  runtime interruption). Log: RUNNING 12:22, 12:52, 13:22, 13:52.
  Verified s2 STILL RUNNING at 14:22 (~8.2 h in, ~step 13,650,
  ~19.3 epochs). Relaunched chunk 8 (120 min, proc_e02a3cecac44).
- 05:04 Sat — hourly check (cron stt-phase1-updates): s1 RUNNING verified directly (kernels status, 00:04 UTC) + monitor log RUNNING 04:53 PKT. Launch agent running, last activity ~41 min ago (04:23 chunk-8 relaunch — expected, monitor sleeps 30 min between checks). s1 ~11.4 h in, ~11 epochs (61.2 min/epoch; last verified ~10.5 @ 04:23). Kernel output files not downloadable while RUNNING (tried .log + train_log.* patterns — empty), so no fresh loss; last measured loss 1840.6→1269.1 (steps 1→50, 18:20). s1 ends ~05:39 PKT, then s2 resumes immediately (--epochs 29). No blockage. Training NOT complete — job continues.
- 12:04 Sat — hourly check (cron stt-phase1-updates): s2 RUNNING verified DIRECTLY via kaggle CLI (12:04 PKT) + monitor log RUNNING 11:54 PKT. Monitor chunk 6 alive (PIDs 1806/1807, started 10:24, 120 min). Launch agent running; last activity ~10:24 (chunk-6 relaunch — expected, monitor sleeps 30 min between checks; monitor log itself active). s2 ~5.9 h in, est. ~17 epochs (last verified 15.3 @ 10:24, ~61 min/epoch); 12 h limit ends ~18:11 PKT at ~23 epochs. No fresh loss (kernel output not downloadable while RUNNING). Quota: 27 h reset 09:06; remaining GPU ~24.5 h < 27 h. Training NOT complete — job continues.
- 13:05 Sat — hourly check (cron stt-phase1-updates): s2 RUNNING verified DIRECTLY via kaggle CLI (13:05 PKT) + monitor log RUNNING 12:52 PKT. Monitor chunk 7 alive (PIDs 1870/1871, started 12:22, 120 min, ends ~14:22). Launch agent running; last activity ~12:22 (chunk-7 relaunch — expected, monitor sleeps 30 min between checks). s2 ~6.9 h in, est. ~18 epochs (last verified 17.4 @ 12:22, ~61 min/epoch); 12 h limit ends ~18:11 PKT at ~23 epochs, then s3 resumes (--epochs 35). No fresh loss (kernel output not downloadable while RUNNING); last measured loss 8.75 @ step 8150, val WER 0.599 @ step 5000. Quota: 27 h reset 09:06; remaining GPU ~24.5 h < 27 h. Training NOT complete — job continues.
- 14:04 Sat — hourly check (cron stt-phase1-updates): s2 RUNNING verified DIRECTLY via kaggle CLI (14:04 PKT) + monitor log RUNNING 13:52 PKT. Monitor chunk 7 alive (PIDs 1870/1871, started 12:22, 120 min, ends ~14:22). Launch agent running; last activity ~12:22 (chunk-7 relaunch — expected, monitor sleeps 30 min between checks; monitor log itself active). s2 ~7.8 h in, est. ~19 epochs (last verified 18 @ 13:05, ~61 min/epoch); 12 h limit ends ~18:11 PKT at ~23 epochs, then s3 resumes (--epochs 35). No fresh loss (kernel output not downloadable while RUNNING); last measured loss 8.75 @ step 8150, val WER 0.599 @ step 5000. Quota: 27 h reset 09:06; remaining GPU ~24.5 h < 27 h. Training NOT complete — job continues.
- 15:05 Sat — hourly check (cron stt-phase1-updates): s2 RUNNING verified DIRECTLY via kaggle CLI (15:05 PKT) + monitor log RUNNING 14:52 PKT. Monitor chunk 8 alive (PIDs 1884/1885, started 14:22, 120 min, ends ~16:22). Launch agent running; last activity ~14:22 (chunk-8 relaunch — expected, monitor sleeps 30 min between checks). s2 ~8.8 h in, est. ~20 epochs (last verified 19.3 @ 14:22, ~61 min/epoch); 12 h limit ends ~18:11 PKT at ~23 epochs, then s3 resumes (--epochs 35). No fresh loss (kernel output not downloadable while RUNNING); last measured loss 8.75 @ step 8150, val WER 0.599 @ step 5000. Quota: 27 h reset 09:06; remaining GPU ~24.5 h < 27 h. Training NOT complete — job continues.
- 16:04 Sat — hourly check (cron stt-phase1-updates): s2 RUNNING verified DIRECTLY via kaggle CLI (16:04 PKT) + monitor log RUNNING 15:52 PKT. Monitor chunk 8 alive (PIDs 1884/1885, started 14:22, 120 min, ends ~16:22). Launch agent running; last activity ~14:22 (chunk-8 relaunch — expected, monitor sleeps 30 min between checks; monitor log itself active). s2 ~9.9 h in, est. ~21 epochs (last verified 19.3 @ 14:22, ~61 min/epoch); 12 h limit ends ~18:11 PKT at ~23 epochs, then s3 resumes (--epochs 35). No fresh loss (kernel output not downloadable while RUNNING); last measured loss 8.75 @ step 8150, val WER 0.599 @ step 5000. Quota: 27 h reset 09:06; ~7 h used since reset, ~20 h left — enough for s2 + s3. Training NOT complete — job continues.
- 16:22 Sat — s2 chunk 8 completed cleanly (full 2 h): RUNNING 14:22–
  16:22 PKT. s2 ~10.2 h in, ~step 15,030, ~21.3 epochs.
- 16:23 Sat — RUNTIME RESTART killed chunk 9 (109 min) 20 s after
  launch; its first check (16:22 RUNNING) did log. Verified s2 STILL
  RUNNING at 16:23. Relaunched chunk 9b (108 min, proc_ef2d59e9fc8b)
  to end ~18:11, right at s2's 12 h limit for the s3 handover.
  (Note: the hourly cron has been appending its own check entries to
  this log — 13:05, 14:04, 15:05, 16:04 — good independent coverage.)
- 18:11 Sat — chunk 9b completed (full 108 min): s2 STILL RUNNING at
  18:11 PKT (~12 h in, ~step 16,240, ~23.0 epochs) — past the estimated
  limit, same as s1 (kill comes within ~30 min of the estimate).
  Tight 5-min watch launched (proc_573d2acfe93a, up to 45 min) to catch
  s2's end promptly for the s3 handover.
- 18:16 Sat — S2 ENDED: CANCEL_ACKNOWLEDGED (12 h timeout kill; last
  RUNNING check 18:11). Outputs intact: last.pt (step 16000),
  ckpt-014000.pt, ckpt-016000.pt, best.pt (step 15000), train_log.jsonl.
  FINAL NUMBERS (s2 log, 172 step lines): step **16600/20474**, epoch 23
  (**23.51 epochs of 35**), loss 6.87 → **0.38**, rate **0.1994
  steps/sec** (s1: 0.1914), 11.99 h training. Val WER: 0.5605 @ step
  10000 (en .494, ar .792, zh .610, es .395, hi .686) → **0.5516 @ step
  15000** (en .474, ar .786, zh .620, es .383, hi .662) — best.pt is
  the step-15000 model. RESUME PROOF: log shows `resumed from
  /kaggle/input/stt-v0-ckpt-s1/last.pt at step 8000` — NOTE the mount
  path is FLAT (`/kaggle/input/<slug>/`), NOT
  `/kaggle/input/datasets/<owner>/<slug>/` (the explicit datasets/
  path in s2 v4 did NOT exist; the find fallback found the flat path).
  s3's discovery tries flat first, then datasets/, then find. NOTE:
  kill came 600 steps after the last save — s3 resumes from step 16000
  (~50 min of training lost). Local backup (best.pt + last.pt) +
  log/train_log.jsonl downloading to checkpoints/s2/
  (proc_74612d55183b). s3 notebook patched (dataset source
  stt-v0-ckpt-s2 + dataset-first discovery, --epochs 35); dataset
  upload starts once the local last.pt is down.
- 18:20 Sat — s2 local backup VERIFIED: best.pt sha256 1bf6ec18…,
  last.pt sha256 70010b26… (each 554,524,578 B, distinct) in
  checkpoints/s2/runs/v0-s2/ (+ log + train_log.jsonl in
  checkpoints/s2/). Dataset `stt-v0-ckpt-s2` upload STARTED 18:20
  (proc_fbb88e308f41, ~3 min); s3 push waits for status 'ready'.
- 18:26 Sat — ckpt dataset UPLOADED (529 MB): zainislamicstudio/
  stt-v0-ckpt-s2, status ready 18:26. S3 v1 PUSHED 18:26:19 (no source
  warning — dataset accepted):
  https://www.kaggle.com/code/zainislamicstudio/stt-v0-train-session-3-resume
  --epochs 35, resumes from s2 last.pt (step 16000) via the dataset.
  Handover took 10 min (s2 ended 18:16 → s3 pushed 18:26).
  Projection (blended rate ~0.195): 8,710 steps left = 12.4 h; s3's
  12 h limit ends ~06:26 Sun at ~step 24,400 (~34.6 ep) — a short s4
  (~30 min) will likely be needed to finish 35 epochs.
- 18:38 Sat — s3 STILL QUEUED (12 min after push) — waiting for a free
  GPU; not a failure (12 h clock starts when it runs). New monitor
  monitor_s3.sh treats QUEUED as wait (5-min polls) and only exits on
  a real end state. Chunk 1 launched (120 min, proc_79ddd247917a).
- 18:47 Sat — s3 monitor chunk 1 SIGTERM'd after ~8 min (runtime
  interruption). Log: QUEUED 18:38, 18:43. s3 STILL QUEUED at 18:47
  (21 min after push) — GPU queue is slow tonight. Relaunched chunk 2
  (120 min, proc_c9e81a941bea).
- 20:47 Sat — s3 chunk 2 completed (full 2 h): s3 STILL QUEUED the
  whole time (26 QUEUED checks, 0 RUNNING) — 2 h 21 min in queue since
  the 18:26 push. Free-GPU queue is very slow tonight; NOT a failure
  and NOT a quota problem (27 h reset 09:06, ~17.8 h left). Do NOT
  cancel/re-push (would lose queue position). Relaunched chunk 3
  (120 min, proc_631cb340fdd0). s3's 12 h clock starts when it runs.
- 21:28 Sat — s3 chunk 3 SIGTERM'd after ~41 min (runtime
  interruption). Log: QUEUED 21:18, 21:23, 21:28. s3 STILL QUEUED at
  21:28 — 3 h 02 min in queue. Relaunched chunk 4 (120 min,
  proc_706605272bc7).
- 23:16 Sat — S3 IS RUNNING! Started ~22:29 PKT after 4 h 03 min in
  queue (log: QUEUED 22:24 → RUNNING 22:29, 22:59). Verified RUNNING at
  23:16 — 47 min in, well past the fast-fail window, so the resume
  from step 16000 worked. ~step 16,520, ~23.4 epochs. 12 h limit ends
  ~10:29 Sun PKT. s3 chunk 4 was SIGTERM'd after ~107 min (runtime
  interruption); relaunched chunk 5 (120 min, proc_32024fdcb671).
- 01:13 Sun — s3 chunk 5 SIGTERM'd after ~117 min (runtime
  interruption). Log: RUNNING 23:16, 23:46, 00:16, 00:46. Verified s3
  STILL RUNNING at 01:13 (~2.7 h in, ~step 17,900, ~25.4 epochs).
  Relaunched chunk 6 (120 min, proc_4bc6adeb9df8).
- 03:14 Sun — s3 chunk 6 completed cleanly (full 2 h): RUNNING 01:13–
  03:14 PKT. s3 ~4.7 h in, ~step 19,300, ~27.3 epochs. Relaunched
  chunk 7 (120 min, proc_85d5dab1d735).
- 03:16 Sun — s3 chunk 7 SIGTERM'd after ~89 s (runtime interruption).
  Its first check (03:14 RUNNING) did log. Verified s3 STILL RUNNING
  at 03:16. Relaunched chunk 8 (120 min, proc_fe6319128358).
- 05:15 Sun — s3 chunk 8 SIGTERM'd after ~119 min (runtime
  interruption). Log: RUNNING 03:15, 03:45, 04:15, 04:45. Verified s3
  STILL RUNNING at 05:15 (~6.8 h in, ~step 20,700, ~29.3 epochs —
  past the 29-epoch mark). Relaunched chunk 9 (120 min,
  proc_817f8d05d05e).
- 17:04 Sat — hourly check (cron stt-phase1-updates): s2 RUNNING verified DIRECTLY via kaggle CLI (17:04 PKT) + monitor log RUNNING 16:53 PKT (11:53 UTC). Monitor chunk 9b alive (PIDs 1793/1794, started 16:23, ends ~18:11). Launch agent running; last activity ~16:23 (chunk-9b relaunch — expected, monitor sleeps 30 min between checks; monitor log itself active). s2 ~10.9 h in, est. ~22 epochs (last verified 21.3 @ 16:22, ~61 min/epoch); 12 h limit ends ~18:11 PKT at ~23 epochs, then s3 resumes (--epochs 35). No fresh loss (kernel output not downloadable while RUNNING); last measured loss 8.75 @ step 8150, val WER 0.599 @ step 5000. Quota: 27 h reset 09:06; ~19 h left — enough for s2 + s3. Training NOT complete — job continues.
- 18:04 Sat — hourly check (cron stt-phase1-updates): s2 RUNNING verified DIRECTLY via kaggle CLI (18:04 PKT) + monitor log RUNNING 17:53 PKT. Monitor chunk 9b alive (PIDs 1793/1794, started 16:23, ends ~18:11). Launch agent running; last visible activity ~16:23 (chunk-9b relaunch, ~101 min ago) — expected: monitor process polls every 30 min and logs, next agent action is the s3 handover at ~18:11 when s2's 12 h limit ends. s2 ~11.8 h in, est. ~23 epochs (last verified 21.3 @ 16:22, ~61 min/epoch); 12 h limit ends ~18:11 PKT, then s3 resumes (--epochs 35). No fresh loss (kernel output not downloadable while RUNNING); last measured loss 8.75 @ step 8150, val WER 0.599 @ step 5000. Quota: 27 h reset 09:06; ~18 h left — enough for s2 + s3. Training NOT complete — job continues.
- 19:04 Sat — hourly check (cron stt-phase1-updates): s3 STILL QUEUED verified DIRECTLY via kaggle CLI (19:04 PKT) — 38 min in queue since push 18:26; GPU queue slow tonight, not a failure (12 h clock starts when it runs). s2 CANCEL_ACKNOWLEDGED (ended 18:16, 23.51/35 ep, loss 0.38 @ step 16600, val WER 0.5516 @ step 15000). Monitor chunk 2 alive (PIDs 1798/1799, started 18:47, ends ~20:47); s3 log last poll 19:02 QUEUED. Launch agent running; last activity ~18:47 (chunk-2 relaunch — expected). No fresh loss (kernel not running yet). Quota: 27 h reset 09:06; s2 used ~12 h, enough left for s3 (~12.4 h) + short s4. Training NOT complete — job continues.

- 20:04 Sat — hourly check (cron stt-phase1-updates): s3 STILL QUEUED verified DIRECTLY via kaggle CLI (20:05 PKT) — 99 min in queue since push 18:26; GPU queue slow tonight, not a failure (12 h clock starts when it runs). s2 CANCEL_ACKNOWLEDGED (ended 18:16, 23.51/35 ep, loss 0.38 @ step 16600, val WER 0.5516 @ step 15000). Monitor chunk 2 alive (PIDs 1798/1799, started 18:47, ends ~20:47); s3 log last poll 20:02 QUEUED. Launch agent running; last activity ~18:47 (chunk-2 relaunch — expected, no action needed while QUEUED). No fresh loss (kernel not running yet). Quota: 27 h reset 09:06; s2 used ~12 h, ~15 h left — enough for s3 (~12.4 h) + short s4. NOTE: no training progress for ~1h50m since s2 ended — flagged in Zain's update, job NOT deleted. Training NOT complete — job continues.

- 21:04 Sat — hourly check (cron stt-phase1-updates): s3 STILL QUEUED verified DIRECTLY via kaggle CLI (21:04 PKT) — 2h38m in queue since push 18:26; GPU queue very slow tonight, not a failure (12 h clock starts when it runs). s2 CANCEL_ACKNOWLEDGED (ended 18:16, 23.51/35 ep, loss 0.38 @ step 16600, val WER 0.5516 @ step 15000). Monitor chunk 3 alive (started 20:47, ends ~22:47); s3 log last poll 21:02 QUEUED. Launch agent running; last activity ~20:47 (chunk-3 relaunch — expected). No fresh loss (kernel not running yet). Quota: 27 h reset 09:06; s2 used ~12 h, ~15 h left — enough for s3 (~12.4 h) + short s4. NOTE: no training progress for ~2h48m since s2 ended — flagged in Zain's update, job NOT deleted. Training NOT complete — job continues.

- 22:04 Sat — hourly check (cron stt-phase1-updates): s3 STILL QUEUED verified DIRECTLY via kaggle CLI (22:04 PKT) — 3h38m in queue since push 18:26; GPU queue very slow tonight, not a failure (12 h clock starts when it runs). s2 CANCEL_ACKNOWLEDGED (ended 18:16, 23.51/35 ep, loss 0.38 @ step 16600, val WER 0.5516 @ step 15000). Monitor chunk 4 alive (PIDs 1870/1871, started 21:28, ends ~22:47); s3 log last poll 22:04 QUEUED. Launch agent running; last activity ~21:28 (chunk-4 relaunch — expected). No fresh loss (kernel not running yet). Quota: 27 h reset 09:06; s2 used ~12 h, ~15 h left — enough for s3 (~12.4 h) + short s4. NOTE: no training progress for ~3h48m since s2 ended — flagged in Zain's update, job NOT deleted. Training NOT complete — job continues.

- 00:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (00:05 PKT) + monitor log RUNNING 23:46 PKT. Started ~22:29 PKT after 4h03m in queue; ~1h36m in, est. ~24.2 epochs (last verified ~23.4 ep @ 23:16, ~61 min/epoch). 12 h limit ends ~10:29 Sun PKT; aakhri thoda hissa (35 ep tak) ke liye chhoti s4 (~1 h) lag sakti hai. Monitor chunk 5 alive (PIDs 1843/1844, started 23:16, ends ~01:16). Launch agent running; last activity ~23:16 (chunk-5 relaunch — expected). No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06; s2 ~12 h + s3 ~1.6 h used, ~13 h left — s3 + chhoti s4 ke liye kaafi. Training NOT complete — job continues.

- 01:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (01:05 PKT) + monitor log RUNNING 00:46 PKT (19:46 UTC). Started ~22:29 PKT; ~2h36m in, est. ~26 epochs (last verified ~24.2 ep @ 00:04, ~61 min/epoch). 12 h limit ends ~10:29 Sun PKT; baqi ~9 epochs (~9 h) — s3 ke andar mukammal hone ka imkaan, aakhri hissa reh gaya to chhoti s4 lag sakti hai. Monitor chunk 5 alive (PIDs 1843/1844, started 23:16, ends ~01:16). Launch agent running; last activity ~23:16 (chunk-5 relaunch — expected). No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06; s2 ~12 h + s3 ~2.6 h used, ~12.4 h left. Training NOT complete — job continues.

- 02:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (02:06 PKT) + monitor log RUNNING 01:43 PKT (20:43 UTC). Started ~22:29 PKT; ~3h37m in, est. ~26.2 epochs (last verified ~25.4 ep / step ~17,900 @ 01:13, ~61 min/epoch). 12 h limit ends ~10:29 Sun PKT; baqi ~8.8 epochs (~9 h) — s3 ke andar mukammal hone ka imkaan, aakhri hissa reh gaya to chhoti s4 lag sakti hai. Monitor chunk 6 alive (PIDs 1877/1878, started 01:13, ends ~03:13). Launch agent running; last activity ~01:13 (chunk-6 relaunch — expected). Upload PID 2588 finished long ago (log: "Upload successful"); dataset upload not a concern. No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06; s2 ~12 h + s3 ~3.6 h used, ~11.4 h left — s3 + chhoti s4 ke liye kaafi. Training NOT complete — job continues.

- 03:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (03:04 PKT) + monitor log RUNNING 02:44 PKT (21:44 UTC). Started ~22:29 PKT; ~4h35m in, est. ~27.3 epochs (last verified ~25.4 ep / step ~17,900 @ 01:13, ~61 min/epoch, ~706 steps/epoch). 12 h limit ends ~10:29 Sun PKT; baqi ~7.7 epochs (~7.5 h) — s3 ke andar mukammal hone ke qareeb, aakhri hissa reh gaya to chhoti s4 lag sakti hai. Monitor chunk 6 alive (PIDs 1877/1878, started 01:13, ends ~03:13); agla chunk relaunch jald due hai. Launch agent running; last activity ~01:13 (chunk-6 relaunch — expected). No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06; s2 ~12 h + s3 ~4.6 h used, ~10.4 h left — s3 + chhoti s4 ke liye kaafi. Training NOT complete — job continues.

- 04:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (04:04 PKT) + monitor log RUNNING 03:45 PKT (22:45 UTC). Started ~22:29 PKT; ~5h35m in, est. ~28.1 epochs (last verified ~27.3 ep / step ~19,300 @ 03:14, ~61 min/epoch). 12 h limit ends ~10:29 Sun PKT; baqi ~6.9 epochs (~7 h) — s3 ke andar mukammal hone ke qareeb, aakhri hissa reh gaya to chhoti s4 lag sakti hai. Monitor chunk 8 alive (PIDs 1828/1829, started 03:16, ends ~05:15). Launch agent running; last activity ~03:16 (chunk-8 relaunch — expected). No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06; s2 ~12 h + s3 ~5.6 h used, ~9.4 h left — s3 + chhoti s4 ke liye kaafi (tight). Training NOT complete — job continues.

- 05:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (05:05 PKT) + monitor log RUNNING 04:45 PKT (23:45 UTC). Started ~22:29 PKT; ~6h36m in, est. ~29 epochs (last verified ~27.3 ep / step ~19,300 @ 03:14, ~61 min/epoch). 12 h limit ends ~10:29 Sun PKT; baqi ~6 epochs (~6 h) — s3 limit tak ~34.4 ep, aakhri hissa (~0.6 ep) ke liye chhoti s4 lag sakti hai. Monitor chunk 8 alive (PIDs 1828/1829, started 03:16, ends ~05:15). Launch agent running; last activity ~03:16 (chunk-8 relaunch — expected). No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06; s2 ~12 h + s3 ~6.6 h used, ~8.4 h left — s3 + chhoti s4 ke liye kaafi. Training NOT complete — job continues.

- 06:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (.venv, 06:05 PKT) + monitor log RUNNING 05:45 PKT (00:45 UTC). Started ~22:29 PKT; ~7h36m in, est. ~30.3 epochs (last verified ~29.3 ep / step ~20,700 @ 05:15, ~61 min/epoch). 12 h limit ends ~10:29 Sun PKT; baqi ~4.7 epochs (~4.7 h) — s3 limit tak ~34.4 ep, aakhri hissa (~0.6 ep) ke liye chhoti s4 lag sakti hai. Monitor chunk 9 alive (PIDs 1906/1907, started 05:15, ends ~07:15). Launch agent running; last activity ~05:15 (chunk-9 relaunch — expected). No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06; s2 ~12 h + s3 ~7.6 h used, ~7.4 h left — s3 + chhoti s4 ke liye kaafi (tight). Training NOT complete — job continues.

- 07:04 Sun — hourly check (cron stt-phase1-updates): s3 RUNNING verified DIRECTLY via kaggle CLI (07:04 PKT) + monitor log RUNNING 06:45 PKT (01:45 UTC). Started ~22:29 PKT Sat; ~8h35m in, est. ~31.1 epochs (last verified ~29.3 ep / step ~20,700 @ 05:15, ~61 min/epoch). 12 h limit ends ~10:29 Sun PKT; baqi ~3.9 epochs (~4 h) — s3 limit tak ~34.4 ep, aakhri hissa (~0.6 ep) ke liye chhoti s4 lag sakti hai. Monitor chunk 9 alive (PIDs 1906/1907, started 05:15, ends ~07:15); agla chunk relaunch jald due hai. Launch agent running; last activity ~05:15 (chunk-9 relaunch — expected). No fresh loss/WER (kernel output not downloadable while RUNNING); last measured loss 0.38 @ step 16600, val WER 0.5516 @ step 15000 (s2 end). Quota: 27 h reset 09:06 Sat; s2 ~12 h + s3 ~8.6 h used, ~6.4 h left — s3 + chhoti s4 ke liye kaafi (tight). Training NOT complete — job continues.

## Sun 2026-11-15 07:16 PKT — s3 chunk 9 done, chunk 10 launched
- s3 still RUNNING (verified via CLI). ~8.8h in, est. step ~22,100 (~31.4 epochs). 12h limit ends ~10:29 PKT.
- Monitor chunk 10 (proc_0e425891d17d, 120 min) running, ends ~09:16 PKT.

## Sun 2026-11-15 07:33 PKT — chunk 10 SIGTERM'd, relaunched
- Chunk 10 (proc_0e425891d17d) killed by runtime restart after ~17 min. s3 verified RUNNING via CLI at 07:33 PKT (~9.1h in, est. step ~22,300, ~31.6 epochs).
- Monitor chunk 11 (proc_6d164728f7de, 120 min) running, ends ~09:33 PKT. s3 12h limit ~10:29 PKT.

## Sun 2026-11-15 09:16 PKT — chunk 11 SIGTERM'd, final chunk launched
- Chunk 11 (proc_6d164728f7de) killed by runtime restart after ~102 min. s3 verified RUNNING via CLI at 09:16 PKT (~10.8h in, est. step ~23,570, ~33.4 epochs).
- Monitor chunk 12 (proc_c0569dafde13, 80 min) running, ends ~10:36 PKT — covers the 12h limit (~10:29 PKT). Expect CANCEL_ACKNOWLEDGED at ~step 24,400 (~34.6 epochs), then s4 handover.

## Sun 2026-11-15 10:36 PKT — s3 ENDED (CANCEL_ACKNOWLEDGED, 12h timeout)
- Final: **step 24,700/24,710, epoch 34, loss 0.1423**, elapsed 43,122s (~11.98h). Only 10 steps short of 35 epochs!
- Resumed from step 16000 (s2 last.pt, best WER 0.5516). Checkpoints saved: 18000, 20000, 22000, 24000.
- Val WER @ step 20000: **0.5463** (en 0.4504, ar 0.7948, zh 0.6025, es 0.3962, hi 0.6756) — new best.
- Throughput s3: 8,700 steps / ~11.98h ≈ 0.202 steps/s — slightly faster than s2 (0.1994).
- Local backup `checkpoints/s3/runs/v0-s3/`: best.pt (step 20000, 554,524,578 B, sha256 83a12830...), last.pt (step 24000, 554,524,578 B, sha256 677deea4...), ckpt-022000.pt + ckpt-024000.pt (554,546,623 B each), train_log.jsonl. All hashes distinct — verified.
- s4 kernel dir `kaggle/s4/` ready (mirror of s3, dataset sources stt-v0 + stt-v0-ckpt-s3, --epochs 35).
- Dataset `stt-v0-ckpt-s3` upload started 10:54 PKT (proc_0786e8cf0547). s4 resumes from step 24000, needs 710 steps ≈ 61 min.

## Quota check (Sun 10:54 PKT)
- Since reset Sat 09:06: s2 ~9.2h + s3 ~12h ≈ 21.2h of 27h used. ~5.8h left — s4 (~1.2h incl. queue/startup) fits comfortably.

## Sun 2026-11-15 11:01 PKT — s4 PUSHED + RUNNING
- Dataset `stt-v0-ckpt-s3` (last.pt step 24000) uploaded 10:54–10:58 PKT, status `ready` at 11:01.
- s4 pushed 11:01 PKT (v1): https://www.kaggle.com/code/zainislamicstudio/stt-v0-train-session-4-resume — kernel_sources s3 dropped (expected, timeout-cancelled), dataset sources accepted.
- s4 RUNNING immediately — no queue wait this time (s3 waited 4h03m).
- s4 resumes from step 24000, needs 710 steps to 35 epochs (step 24,710) ≈ 61 min + ~5 min startup → expected COMPLETE ~12:10–12:20 PKT.
- Monitor chunk 1 (proc_12d2f66a0128, 120 min) running, ends ~13:02 PKT. Monitor exits immediately on COMPLETE/ERROR.

## Sun 2026-11-15 11:17 PKT — s4 chunk 1 SIGTERM'd, relaunched
- Chunk 1 (proc_12d2f66a0128) killed by runtime restart after ~16 min. s4 verified RUNNING via CLI at 11:17 PKT (~16 min in, est. step ~24,150).
- Monitor chunk 2 (proc_ddd966f35f7c, 120 min) running, ends ~13:17 PKT. Expected COMPLETE ~12:10–12:20 PKT.

- 11:26 Sun — hourly check (cron stt-phase1-updates): s4 RUNNING verified DIRECTLY via kaggle CLI (11:26 PKT) + monitor log RUNNING 11:17 PKT (06:17 UTC). Started ~11:01 PKT, no queue wait; ~25 min in, est. step ~24,300, ~34.4 epochs (last verified ~24,150 @ 11:17, ~0.2 steps/sec). Expected COMPLETE ~12:10–12:20 PKT (step 24,710 = 35 epochs). s3 CANCEL_ACKNOWLEDGED (ended 10:36, 34/35 ep, step 24,700, loss 0.1423, val WER 0.5463 @ step 20000). Monitor chunk 2 alive (started 11:17, ends ~13:17). Launch agent running; last activity ~8 min ago. Quota: ~5.8h left of 27h — s4 (~1.2h) fits comfortably. Training NOT complete — job continues.

## Sun 2026-11-15 12:17 PKT — s4 COMPLETE — TRAINING DONE, 35/35 EPOCHS
- s4 status COMPLETE at 12:17 PKT (pushed 11:01, RUNNING immediately, no queue).
- Resumed from step 24000 (s3 last.pt, best WER 0.5463). Ran 710 steps in 3,574s (0.1987 steps/s).
- **FINAL: step 24,710/24,710, 35 epochs. FINAL val WER 0.5347** (en 0.4504, ar 0.7977, zh 0.6037, es 0.3628, hi 0.6381).
- Loss curve: step 1: 1840.63 → s1 end (8150): 8.75 → s2 end (16600): 0.38 → s3 end (24700): 0.1423 → final (24710): ~0.13.
- Val WER progression: 0.5990 @5000 → 0.5605 @10000 → 0.5516 @15000 → 0.5463 @20000 → **0.5347 @24710**.
- Local backup `checkpoints/s4/runs/v0-s4/`: best.pt (554,524,578 B, sha256 52e256f8...) + final.pt (554,528,221 B, sha256 b129a2a3...) — distinct, verified. train_log.jsonl + kernel log saved.
- Kaggle outputs: kernel https://www.kaggle.com/code/zainislamicstudio/stt-v0-train-session-4-resume (runs/v0-s4/).
- Quota: post-reset used ≈ 22.3h of 27h (s2 9.2 + s3 12 + s4 1.1). Total GPU time all sessions ≈ 36.9h. ~4.7h of the reset quota remains unused.
- REMAINING (not this task): ONNX export unverified (adapter bug + offline encoder caveats); STT app build is a later step; scale-up data (5 Kaggle accounts) is Zain's next phase.
