#!/usr/bin/env bash
# EXP-017 stage 1: PMC-OA scan with auto-retry (AMD iGPU driver hangs can kill the CUDA context).
# Resumable: every finished 10k-entry chunk has a done-marker in outputs/exp017/chunks/.
set -eo pipefail
PY=.venv/Scripts/python.exe
CFG=configs/exp017_scan.yaml
LOG=outputs/exp017/scan.log
echo "=== START $(date -Iseconds)" | tee -a "$LOG"
ok=0
for attempt in $(seq 1 40); do
  if $PY scripts/run_exp017_scan.py --config $CFG --step scan 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$LOG"; then
    ok=1; break
  fi
  echo "=== attempt $attempt failed $(date -Iseconds); retry in 60 s" | tee -a "$LOG"
  sleep 60
done
[ "$ok" = 1 ] || { echo "=== GAVE UP $(date -Iseconds)" | tee -a "$LOG"; exit 1; }
$PY scripts/run_exp017_scan.py --config $CFG --step merge 2>&1 | tee -a "$LOG"
echo "=== ALL DONE $(date -Iseconds)" | tee -a "$LOG"
