#!/bin/bash
# Gu 2024 reproduction on the lab server (docs/M22_LOG.md "Gu 2024 reproduction: protocol"): one config per GPU,
# train -> test -> score, nice 19, one CPU thread each. A job starts only when fewer than 8 of this user's CPU-bound
# processes (all-pairs workers, comparison runs, reproduction jobs) are running, so the total stays <= 8.
B=/media/sdd6/antonio_urbanmorph
cd $B/UrbanismProject
busy() { pgrep -u "$USER" -f "m22_factorial.py run|m22_h2h.py run|m22_gu_repro.py (train|test|score)" | wc -l; }
gpu=0
for cfg in model4 model4_ours model5; do
  while [ "$(busy)" -ge 8 ]; do sleep 30; done
  mkdir -p outputs/m22/h2h/gu_repro/$cfg
  ( export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    for step in train test score; do
      nice -n 19 $B/venv-gpu/bin/python scripts/m22_gu_repro.py $step $cfg || { echo "FAILED $step"; exit 1; }
    done; echo DONE ) >> outputs/m22/h2h/gu_repro/$cfg/run.log 2>&1 &
  echo "$(date -u +%FT%TZ) started $cfg on GPU $gpu"
  gpu=$((gpu + 1)); sleep 60
done
wait
