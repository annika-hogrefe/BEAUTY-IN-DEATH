#!/bin/bash
# build.sh [preview]  - runs the whole pipeline; finished frames are kept, so it can be stopped and resumed
set -e; cd "$(dirname "$0")/.."; mkdir -p build
python scripts/01_terrain.py; python scripts/02_sky.py 1; python scripts/07_sound.py
if [ "$1" = preview ]; then
  python scripts/03_landscape.py 12 24 _t; python scripts/04_atmosphere.py _t
  python scripts/05_knight.py --size 270x480 --plate _t --fast --spp 8 --thr .1 --frames 0-503:3 --out preview
  python scripts/06_finish.py build/preview build/preview.mp4 540x960
else
  python scripts/03_landscape.py 26 72; python scripts/04_atmosphere.py
  python scripts/05_knight.py --size 720x1280 --noblur --spp 16 --frames 0-399 --out frames
  python scripts/05_knight.py --size 1458x2592 --noblur --spp 64 --thr .015 --still --out still
  python scripts/06_finish.py build/frames three_arrows.mp4 1080x1920 --still build/still/0432.exr --cut 384
fi
