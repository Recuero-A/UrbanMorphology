#!/bin/sh
# M22 Machu Picchu demo, repeated with the FINAL TNgL checkpoint (docs/M22_LOG.md "Machu Picchu demo with the
# hierarchical generator"). Run on the lab server from the repo root; it waits until the runner log says the
# retraining finished, freezes a copy of best.pt, then runs both regions (ridge first) with tag "final" (<= 6 cores, nice 19).
#   nohup sh scripts/m22_hier_site_final.sh > outputs/m22/hier/machu/final.log 2>&1 &
set -e
P=${PY:-/media/sdd6/antonio_urbanmorph/venv/bin/python}
until grep -q "local_train finished" outputs/m22/run_local/runner.log; do sleep 600; done
cp checkpoints/m22/TNgL_s0/best.pt outputs/m22/hier/machu/TNgL_final.pt
for R in ridge ellipse; do
  HIER_REGION=$R nice -n 19 "$P" scripts/m22_hier_site.py all --ckpt outputs/m22/hier/machu/TNgL_final.pt --tag final --workers 6
done
