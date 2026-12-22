#!/bin/sh
# M22 KAIST / Gung-dong / Eoeun-dong demo (configs/sites/kaist_gungdong.json), repeated with the FINAL TNgL checkpoint
# (docs/M22_LOG.md "KAIST + Gung-dong + Eoeun-dong demo"). Run on the lab server from the repo root; it waits until the
# runner log says the retraining finished and the Machu final rerun (scripts/m22_hier_site_final.sh) is done, freezes a
# copy of best.pt, then runs v6 + TNgL (+ block closure), seeds 1-3, tag "final" (<= 6 cores, nice 19).
#   nohup sh scripts/m22_hier_kaist_final.sh > outputs/m22/hier/kaist_gungdong/final.log 2>&1 &
set -e
P=${PY:-/media/sdd6/antonio_urbanmorph/venv/bin/python}
until grep -q "local_train finished" outputs/m22/run_local/runner.log; do sleep 600; done
while pgrep -f "m22_hier_site_final.sh" > /dev/null; do sleep 300; done      # one 6-core job at a time
cp checkpoints/m22/TNgL_s0/best.pt outputs/m22/hier/kaist_gungdong/TNgL_final.pt
HIER_SITE=kaist_gungdong nice -n 19 "$P" scripts/m22_hier_site.py all --ckpt outputs/m22/hier/kaist_gungdong/TNgL_final.pt --tag final --workers 6
