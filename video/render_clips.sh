#!/bin/bash
# Render every clip the video needs. The main one runs alone so its timings are fair.
cd "$(dirname "$0")/.."
P=.venv/bin/python; B=data/raw/door_02.bag; S=results/full
$P src/reconstruct.py $B $S results/recon --video || exit 1
$P video/overlay.py $B $S results/overlay.mp4 38 14 &
$P video/overlay.py $B $S results/sync_good.mp4 78 34 good &
$P video/overlay.py $B $S results/sync_loose.mp4 78 34 loose_slop &
wait
mkdir -p results/media
ffmpeg -y -loglevel error -ss 30 -i results/recon/recon.mp4 -frames:v 1 -q:v 3 results/media/hero.jpg
