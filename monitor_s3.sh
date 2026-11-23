#!/bin/bash
# Monitor s3: polls kernel status, appends to s3_monitor.log.
# Usage: monitor_s3.sh <minutes>
# QUEUED -> poll every 5 min (waiting for a GPU, not an error).
# RUNNING -> poll every 30 min.
# Exits immediately ONLY on a real end-state KernelWorkerStatus
# (COMPLETE/ERROR/CANCEL_*). Transient CLI/network errors are logged
# and retried after 5 min.
K=/home/hatch/workspace/stt-project/.venv/bin/kaggle
LOG=/home/hatch/workspace/stt-project/s3_monitor.log
END=$(( $(date +%s) + $1 * 60 ))
while [ "$(date +%s)" -lt "$END" ]; do
  ST=$($K kernels status zainislamicstudio/stt-v0-train-session-3-resume 2>&1)
  echo "$(date -u '+%F %T UTC') $ST" >> "$LOG"
  REMAIN=$(( END - $(date +%s) ))
  case "$ST" in
    *RUNNING*)
      SLP=1800; [ "$REMAIN" -lt 1800 ] && SLP=$REMAIN
      sleep "$SLP" ;;
    *QUEUED*)
      SLP=300; [ "$REMAIN" -lt 300 ] && SLP=$REMAIN
      sleep "$SLP" ;;
    *KernelWorkerStatus.*)
      echo "S3 STATUS CHANGED: $ST"; exit 0 ;;
    *)
      echo "$(date -u '+%F %T UTC') TRANSIENT ERROR (no status), retrying in 5 min" >> "$LOG"
      sleep 300 ;;
  esac
done
echo "MONITOR CHUNK DONE: s3 status at $(date -u '+%F %T UTC') (see log tail)"
