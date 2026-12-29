#!/bin/bash
# Gu 2024 Task A arm (amendment B2) on the lab server: pretraining on one V100, then (after the fine-tuning data prep
# has finished) fine-tuning data-parallel on 4 V100s. nice 19, 2 CPU threads per training process. A phase starts only
# when its GPUs hold no other compute process (other users share the box).
#   bash scripts/m22_gu_arm_launch.sh PREP_PID   (PREP_PID = the running `m22_gu_arm.py prep finetune`, or 0)
B=/media/sdd6/antonio_urbanmorph
cd $B/UrbanismProject
O=outputs/m22/h2h/gu_arm
PY=$B/venv-gpu/bin/python
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
free_gpus() {  # $1 = comma list; true when none of them runs a compute process
  local busy
  busy=$(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | sort -u)
  for g in ${1//,/ }; do
    bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $g)
    echo "$busy" | grep -q "$bus" && return 1
  done
  return 0
}
log() { echo "$(date -u +%FT%TZ) $*" >> $O/run.log; }
while ! free_gpus 0; do sleep 60; done
log "pretrain start (GPU 0)"
CUDA_VISIBLE_DEVICES=0 nice -n 19 $PY -I scripts/m22_gu_arm.py train pretrain >> $O/pretrain.log 2>&1 || { log "pretrain FAILED"; exit 1; }
log "pretrain done"
if [ "$1" != "0" ]; then while kill -0 "$1" 2>/dev/null; do sleep 60; done; fi
$B/venv/bin/python -c "import json; r=json.load(open('data/processed/m22/gu_arm/finetune_report.json')); assert r['towns']==141 and not r.get('only'), r.get('towns')" \
  || { log "fine-tuning data incomplete: not starting"; exit 1; }
log "fine-tuning data complete"
while ! free_gpus 0,1,2,3; do sleep 60; done
log "finetune start (GPUs 0-3)"
GU_ACCUM=2 CUDA_VISIBLE_DEVICES=0,1,2,3 nice -n 19 $PY -I scripts/m22_gu_arm.py train finetune >> $O/finetune.log 2>&1 || { log "finetune FAILED"; exit 1; }
log "finetune done"
touch $O/DONE_training
