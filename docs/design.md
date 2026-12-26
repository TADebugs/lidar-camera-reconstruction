# Design: live 3D reconstruction from LiDAR and camera

Approved by Tanmay on 2026-12-25.

## Why
A portfolio project Tanmay can show and explain in interviews. It rebuilds, in
software, the sensor fusion from a 12th grade robot whose files and hardware are
gone. It is inspired by the live 3D view in Tesla FSD v15 (Reality View), but it
draws measured sensor data. It does not use a generative model.

## Goals
- Replay a real robot recording and build a colored 3D world as it plays, seen
  from a chase camera above the robot.
- Turn YOLO boxes into 3D objects through camera frustums and LiDAR points.
- Track the path with RTAB-Map and score it against ground truth.
- Break time sync on purpose and measure what it does to coloring and boxes.
- A narrated demo video, a README, and a walkthrough with a quiz.

## Non-goals
Driving a robot, Raspberry Pi performance claims, matching Tesla's quality.

## Honesty rules
- Always call this a rebuild on public data. Never show it as the original robot.
- "Real time" is only claimed with a measured processing rate next to it.
- From the original, state only what Tanmay confirmed: Kalibr was used, the
  ApproximateTimeSynchronizer setup went wrong, and coloring LiDAR points or
  frustum projection worked in the end.

## Data
M2DGR `door_02` (127 s, outdoor to indoor). Velodyne VLP-32C at 10 Hz, RealSense
D435i color at 15 Hz, IMU, laser tracker ground truth. Credit and link to the
dataset; do not re-upload it.

The published camera to LiDAR rotation is made of exact 90 degree turns, so it is
probably nominal. Check it against image edges before trusting it.

## Approaches
1. **Public dataset (picked):** real sensor noise and ground truth.
2. Gazebo simulation: a drivable robot, but synthetic data and slow on a Mac.
3. KITTI: the fallback if door_02 cannot be used.

## Parts
| Part | Input | Output |
|---|---|---|
| convert | ROS 1 bag | ROS 2 bag with only the topics used |
| sync | stamped messages | camera and LiDAR pairs, with the time gap kept |
| project | points, calibration | pixel and depth per point |
| color | image, projected points | colored points |
| frustum | YOLO boxes, projected points | 3D boxes with distance |
| map | colored points, poses | colored voxel map |
| view | map, boxes, pose | chase camera frames |
| evaluate | paths, ground truth | path error, sync error |

RTAB-Map runs in Docker with LiDAR and IMU for motion, and the camera for place
recognition. The Python parts run on the Mac.
