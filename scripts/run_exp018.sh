#!/usr/bin/env bash
# EXP-018 unattended runner: infer (resumable per chunk; finished chunks are skipped), then analyse.
# Retries up to 6 times with a 90 s pause after a failure (AMD iGPU driver resets, see HANDOFF key facts);
# stops at once if a pre-specified check fails. Exit status comes from python itself (PIPESTATUS).
PY=.venv/Scripts/python.exe
CFG=configs/exp018.yaml
LOG=outputs/exp018/run.log
mkdir -p outputs/exp018
for attempt in 1 2 3 4 5 6; do
  echo "=== infer attempt $attempt $(date -Iseconds)" >> "$LOG"
  $PY scripts/run_exp018.py --config "$CFG" --step infer 2>&1 | grep --line-buffered -v -i -E "warn|Loading weights" >> "$LOG"
  status=${PIPESTATUS[0]}
  if [ $status -eq 0 ]; then echo "=== infer done $(date -Iseconds)" >> "$LOG"; break; fi
  if grep -q "pre-specified check" "$LOG"; then echo "=== STOP: pre-specified check failed" >> "$LOG"; exit 2; fi
  echo "=== infer failed (status $status); retry in 90 s" >> "$LOG"
  sleep 90
  if [ $attempt -eq 6 ]; then echo "=== GIVE UP" >> "$LOG"; exit 1; fi
done
$PY scripts/run_exp018.py --config "$CFG" --step analyse >> "$LOG" 2>&1
status=$?
echo "=== analyse status $status $(date -Iseconds)" >> "$LOG"
exit $status
