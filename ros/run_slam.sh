#!/bin/bash
# usage (inside the container): run_slam.sh <bag folder> <output name> [rate] [use_imu] [record scans: yes/no]
source /opt/ros/jazzy/setup.bash
set -m  # without this, background jobs ignore SIGINT and never stop
OUT=/work/results/$2; mkdir -p "$OUT"; rm -rf "$OUT/odom"
TOPICS="/icp_odom"; [ "${5:-yes}" = yes ] && TOPICS="$TOPICS /velodyne_points/deskewed"
ros2 launch /work/ros/slam.launch.py db:=$OUT/rtabmap.db use_imu:=${4:-true} > "$OUT/slam.log" 2>&1 & L=$!
ros2 bag record -o "$OUT/odom" --use-sim-time --topics $TOPICS > "$OUT/record.log" 2>&1 & R=$!
sleep 6
ros2 bag play "$1" --clock 200 --rate "${3:-1.0}" > "$OUT/play.log" 2>&1
sleep 2
stop() {  # ask nicely, then insist after 10 s
  kill -INT "$1" 2>/dev/null
  for _ in $(seq 20); do kill -0 "$1" 2>/dev/null || return; sleep 0.5; done
  echo "forced stop of $2"; kill -TERM -- "-$1" 2>/dev/null; sleep 1
}
stop $R recorder; stop $L slam
echo "finished"; grep -c "Odom: ratio" "$OUT/slam.log"; grep -i -E "error|exception|died" "$OUT/slam.log" | sort | uniq -c | sort -rn | head -5
grep -E "Odom: ratio" "$OUT/slam.log" | tail -2
