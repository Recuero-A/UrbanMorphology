#!/bin/zsh
# Build the stand-alone walking folder for friends: 3 walker apps (Mac universal + Windows x86_64), each the unchanged
# viewer it uses in walk.sh / walk_snow.sh plus a town menu (picker.gd), and the towns as the viewers' own caches
# (<glb>.scn / .perf.scn, so no 3D file is parsed on their computer). Files are APFS clones (no extra disk space).
#   zsh godot/friends_build/build.sh [OUT] [apps|towns|book|all]     (default OUT: ~/Desktop/UrbanMorph towns; all)
# The photo book PDF (photo_book.py) is made by the towns, book and all steps.
# Needs the Godot 4.7.2 export templates (~/Library/Application Support/Godot/export_templates/4.7.2.stable).
set -e
here=${0:A:h}
proj=${here:h:h}
OUT=${1:-$HOME/Desktop/UrbanMorph towns}
STEP=${2:-all}
B=$HOME/Desktop/UrbanMorph_build
G=$HOME/Downloads/Godot.app/Contents/MacOS/Godot
T=$proj/outputs/trialcities
typeset -A SRC NAME
SRC=(walker $proj/godot/viewer  kaist $HOME/Desktop/UrbanismProject_m21/godot/viewer  snow $HOME/Desktop/UrbanismProject_m21/godot/viewer_snow)
NAME=(walker "UrbanMorph Walker"  kaist "UrbanMorph KAIST jungle"  snow "UrbanMorph Snow town")
mkdir -p "$OUT/Mac" "$OUT/Windows" "$OUT/towns" $B

for id in walker kaist snow; do
  [[ $STEP == towns || $STEP == book ]] && break
  d=$B/$id
  rm -rf $d && mkdir -p $d
  cp ${SRC[$id]}/main.gd ${SRC[$id]}/main.tscn ${SRC[$id]}/project.godot $d/
  cp $here/picker.gd $here/picker.tscn $d/
  # project copy: name, the menu as first scene, this app's town group, vsync on (laptops), ETC2/ASTC import (Mac arm64)
  sed -i '' -e "s|^config/name=.*|config/name=\"${NAME[$id]}\"|" -e 's|^run/main_scene=.*|run/main_scene="res://picker.tscn"|' \
      -e 's|^window/vsync/vsync_mode=0|window/vsync/vsync_mode=1|' $d/project.godot
  printf '\n[urbanmorph]\n\nviewer_id="%s"\n' $id >> $d/project.godot
  grep -q '^\[rendering\]' $d/project.godot && sed -i '' 's|^\[rendering\]|[rendering]\
\
textures/vram_compression/import_etc2_astc=true|' $d/project.godot
  cat > $d/export_presets.cfg <<EOF
[preset.0]

name="macOS"
platform="macOS"
runnable=true
dedicated_server=false
custom_features=""
export_filter="all_resources"
include_filter=""
exclude_filter=""
export_path=""
encrypt_pck=false
encrypt_directory=false
script_export_mode=2

[preset.0.options]

export/distribution_type=1
binary_format/architecture="universal"
custom_template/debug=""
custom_template/release=""
debug/export_console_wrapper=0
application/icon=""
application/bundle_identifier="org.urbanmorph.$id"
application/signature=""
application/app_category="Games"
application/short_version="1.0"
application/version="1.0"
application/min_macos_version_x86_64="10.15"
application/min_macos_version_arm64="11.00"
display/high_res=true
codesign/codesign=1
notarization/notarization=0

[preset.1]

name="Windows"
platform="Windows Desktop"
runnable=true
dedicated_server=false
custom_features=""
export_filter="all_resources"
include_filter=""
exclude_filter=""
export_path=""
encrypt_pck=false
encrypt_directory=false
script_export_mode=2

[preset.1.options]

custom_template/debug=""
custom_template/release=""
debug/export_console_wrapper=0
binary_format/embed_pck=true
texture_format/s3tc_bptc=true
texture_format/etc2_astc=false
binary_format/architecture="x86_64"
codesign/enable=false
application/modify_resources=false
application/icon=""
EOF
  $G --headless --path $d --import > $d/import.log 2>&1 || true
  rm -rf "$d/out" "$OUT/Mac/${NAME[$id]}.app" "$OUT/Mac/${NAME[$id]}.zip" "$OUT/Windows/${NAME[$id]}.exe" && mkdir -p $d/out
  $G --headless --path $d --export-release "macOS" "$d/out/${NAME[$id]}.app" > $d/export_mac.log 2>&1
  $G --headless --path $d --export-release "Windows" "$OUT/Windows/${NAME[$id]}.exe" > $d/export_win.log 2>&1
  # Mac app as a ditto zip: keeps the executable bit and bundle layout through Google Drive's folder downloads
  ditto -c -k --keepParent "$d/out/${NAME[$id]}.app" "$OUT/Mac/${NAME[$id]}.zip"
  print "$id: $(du -sh "$OUT/Mac/${NAME[$id]}.zip" | cut -f1) Mac zip, $(du -sh "$OUT/Windows/${NAME[$id]}.exe" | cut -f1) Windows"
done

[[ $STEP == apps ]] && exit 0
if [[ $STEP != book ]]; then
# towns: the viewers' caches + viewer.json, cloned; index.json without the build-only source paths
python3 - "$here/towns_index.json" "$T" "$OUT/towns" <<'EOF'
import json, os, subprocess, sys
idx, T, dst = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(idx))
for t in d["towns"]:
    src, out = os.path.join(T, t.pop("src")), os.path.join(dst, t["dir"])
    os.makedirs(out, exist_ok=True)
    files = [os.path.splitext(g)[0] + t["cache_ext"] for g in t["glb"]] + ["viewer.json"]
    for f in files:
        s = os.path.join(src, f)
        g = os.path.join(src, os.path.splitext(f)[0].removesuffix(".perf") + ".glb")
        assert os.path.exists(s), s
        if f != "viewer.json":
            assert os.path.getmtime(s) >= os.path.getmtime(g), f"stale cache {s}"
        if os.path.exists(os.path.join(out, f)):
            os.remove(os.path.join(out, f))
        subprocess.run(["cp", "-c", s, os.path.join(out, f)], check=True)
    print(t["id"], "->", t["dir"], files)
json.dump(d, open(os.path.join(dst, "index.json"), "w"), indent=1)
EOF
fi
cp $here/READ_ME.txt "$OUT/READ ME.txt"
# photo book: the Blender photos in book.json + the apps' start views (refresh those with app_shots.sh); needs ReportLab
${PHOTO_BOOK_PY:-$HOME/miniconda3/bin/python} -I $here/photo_book.py --shots $T/photo_book/app_shots \
    --out "$OUT/UrbanMorph photo book.pdf"
du -sh "$OUT"/* "$OUT/towns"/*
