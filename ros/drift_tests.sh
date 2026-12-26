#!/bin/bash
# Run on the Mac: four sensor failure tests, two at a time, then score them.
# Each container gets its own ROS domain. On a shared one they hear each other's clock and scans.
cd "$(dirname "$0")/.."
one() { docker run --rm --name "slam_$2" -e ROS_DOMAIN_ID=$4 -e ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST -v "$PWD":/work \
  introlab3it/rtabmap_ros:jazzy-latest timeout -k 5 200 /work/ros/run_slam.sh /work/data/$1 $2 1.0 $3 no 2>&1 | head -2 | sed "s/^/$2: /"
  echo "$2 clock jumps: $(grep -c 'jump back' results/$2/slam.log)"; }
one door_02 lidar_only false 11 & one imu_bias imu_bias true 12 & wait
one blackout blackout_imu true 13 & one blackout blackout_lidar_only false 14 & wait
.venv/bin/python src/evaluate.py results/eval_drift.json full=results/full lidar_only=results/lidar_only \
  imu_bias=results/imu_bias blackout_imu=results/blackout_imu blackout_lidar_only=results/blackout_lidar_only
