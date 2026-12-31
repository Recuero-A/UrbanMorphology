#!/bin/zsh
# In-app start views for the photo book: each shipped Mac app opens its town from the friends folder (caches only) and
# saves its street-level screenshot from the spawn point, i.e. exactly what a friend sees first. Run after build.sh
# whenever a town changes (about 4 minutes; the latest KAIST city needs about 15 GB of memory).
#   zsh godot/friends_build/app_shots.sh [OUT]     (default OUT: ~/Desktop/UrbanMorph towns)
set -e
here=${0:A:h}
proj=${here:h:h}
T="${1:-$HOME/Desktop/UrbanMorph towns}/towns"
B=$HOME/Desktop/UrbanMorph_build
O=$proj/outputs/trialcities/photo_book/app_shots
tmp=$(mktemp -d)
mkdir -p $O
run() { # id app dir glbs light extra...
  local id=$1 app=$2 dir=$3 glbs=$4 light=$5; shift 5
  local g=""; for x in ${(s:,:)glbs}; do g="${g:+$g,}$T/$dir/$x"; done
  "$B/$app" --resolution 1800x1200 -- --glb "$g" --viewer "$T/$dir/viewer.json" --light $light "$@" \
      --shot "$tmp/$id" > "$tmp/$id.log" 2>&1
  [[ -f $tmp/${id}_street.png ]] || { print "$id: no screenshot (see $tmp/$id.log)"; exit 1 }
  cp $tmp/${id}_street.png $O/
  print "$id: ok"
}
W="walker/out/UrbanMorph Walker.app/Contents/MacOS/UrbanMorph Walker"
K="kaist/out/UrbanMorph KAIST jungle.app/Contents/MacOS/UrbanMorph KAIST jungle"
S="snow/out/UrbanMorph Snow town.app/Contents/MacOS/UrbanMorph Snow town"
run coast "$W" coast scene.glb dusk
run petra "$W" petra scene.glb dusk
run kaist_tropical "$W" kaist_tropical scene.glb dusk
run machu "$W" machu_picchu scene.glb dusk
run snow "$S" yemen_snow scene.glb snownight --snow
run kaist_round2 "$K" kaist_jungle_round2 scene.glb dusk --perf
run kaist_latest "$K" kaist_jungle_latest scene.glb,scene_carpentry.glb,scene_trim.glb dusk --perf
rm -rf $tmp
