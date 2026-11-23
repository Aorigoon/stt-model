#!/bin/bash
# Monitor s1: polls kernel status every 30 min, appends to s1_monitor.log.
# Usage: monitor_s1.sh <minutes>
# Exits immediately (prints the status) ONLY on a real non-RUNNING
# KernelWorkerStatus (COMPLETE/ERROR/...). Transient CLI/network errors
# (no KernelWorkerStatus in output) are logged and retried after 5 min.
K=/home/hatch/workspace/stt-project/.venv/bin/kaggle
LOG=/home/hatch/workspace/stt-project/s1_monitor.log
END=$(( $(date +%s) + $1 * 60 ))
while [ "$(date +%s)" -lt "$END" ]; do
  ST=$($K kernels status zainislamicstudio/stt-v0-train-session-1 2>&1)
  echo "$(date -u '+%F %T UTC') $ST" >> "$LOG"
  case "$ST" in
    *RUNNING*) sleep 1800 ;;
    *KernelWorkerStatus.*)
      echo "S1 STATUS CHANGED: $ST"; exit 0 ;;
    *)
      echo "$(date -u '+%F %T UTC') TRANSIENT ERROR (no status), retrying in 5 min" >> "$LOG"
      sleep 300 ;;
  esac
done
echo "MONITOR CHUNK DONE: s1 still RUNNING at $(date -u '+%F %T UTC')"
