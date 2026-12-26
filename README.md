# 3D reconstruction from LiDAR and camera

A robot drives from a garden path into a building. This project replays its sensors
and builds a colored 3D world as it moves, seen from a camera floating behind it.

[![The colored map growing around the robot](results/media/preview.gif)](https://robot.tanmaydesai.xyz)

**[Explore the map and play the timing game](https://robot.tanmaydesai.xyz)** or
**[watch the 80 second video](https://github.com/TADebugs/lidar-camera-reconstruction/releases/tag/v1.0)** (computer generated voice).

> **What this is.** A 2026 software rebuild of a robot I worked on in 12th grade. The
> original files and hardware are gone. Everything here, including the video and
> numbers, comes from a public dataset, not from that robot. Built with help from an
> AI coding assistant.

## The mistake this is built around

On the original robot I got ROS's `ApproximateTimeSynchronizer` wrong. It pairs each
LiDAR scan with a camera frame taken at about the same time. We fixed it in the end.
Here I broke it on purpose, using ROS's real matcher and real message delays.

| Setup | Pairs made | Typical time gap | Points colored from over 10 px away |
|---|---|---|---|
| Good: sensor time, `slop` 50 ms | 1,245 | 17 ms | **1.1%** |
| Arrival time instead of sensor time | 1,143 | 63 ms | **16.4%** |
| `slop` 500 ms | 1,258 | 85 ms | **28.4%** |

The worst setup made the *most* pairs, so by pair count alone it looks healthiest.
Nothing crashes and nothing warns you. Log the time gap of every pair.

![Coloring error by setup](results/media/chart_sync.png)

## Results

- **Path:** average error (RMSE) of **0.14 m over 56 m** against a laser tracker, with the
  LiDAR replayed at live speed.
- **Speed:** on an Apple M3 Mac the reconstruction takes **24 ms per scan** (95% finish within
  31 ms), and a new scan arrives every 100 ms. That covers photo decoding, YOLO, fusion and
  the map. Drawing a frame takes about 28 ms more.
- **When a sensor fails:** with a healthy LiDAR, losing the IMU or feeding it a false turn
  changed nothing measurable. When the LiDAR dropped out for 3 s in every 15 s, the IMU
  cut the error from **1.92 m to 1.11 m**.

![Path error when a sensor fails](results/media/chart_drift.png)

## How it works

1. **Match** each LiDAR scan with its nearest photo, and keep the time gap.
2. **Move** the points to where they were when the photo was taken, using the SLAM path.
3. **Project** them into the photo with the camera calibration. Drop any point hidden
   behind something nearer.
4. **Color** the points, and add them to a voxel map.
5. **Detect** objects with YOLO. Each 2D box becomes a 3D frustum; the nearest solid
   group of LiDAR points inside it becomes a 3D box.
6. **Draw** it all from a chase camera.

RTAB-Map finds the robot's path from the LiDAR and the IMU, in Docker with ROS 2 Jazzy.

| File | Job |
|---|---|
| `src/fusion.py` | matching, projection, coloring, 3D boxes |
| `src/voxelmap.py` | the growing colored map |
| `src/view.py` | the chase camera |
| `src/reconstruct.py` | runs the whole thing |
| `src/sync_effect.py`, `ros/sync_test.py` | the time sync experiment |
| `src/evaluate.py`, `src/degrade.py`, `ros/drift_tests.sh` | path scoring and sensor failures |
| `video/` | clips, charts, voice and editing for the demo |
| `src/export_web.py`, `site/` | the map and game on the website |

More on the choices behind it: [docs/design.md](docs/design.md).

## Limits

- It replays a recording. It has not run on a robot or a Raspberry Pi.
- The camera colors the map and finds objects. It does not help RTAB-Map find the path.
- At live speed RTAB-Map processed 1,029 of 1,271 scans and skipped the rest.
- RTAB-Map runs first, then the reconstruction. They have not been run
  together, so this is not yet a live system.
- Only people and vehicles get 3D boxes. The small YOLO model mislabeled other things,
  such as calling a bin a suitcase.
- Only the front camera is used, so places it never saw stay gray.
- The tracker follows a point on the robot whose position is not published. I fit that
  offset and a small clock difference (0.14 s) once, on the healthy run, and reuse them.
  Without them the healthy error is 0.21 m.
- All three runs with a healthy LiDAR share the same 0.14 m error. That suggests a common
  cause, such as calibration or the reference itself. I have not found it.
- One recording, one run per test. Small differences between tests may be noise.
- I tried to refine the camera calibration. The gain did not hold up on both halves of
  the drive, so I kept the published values.

## Run it

You need Docker, ffmpeg, [uv](https://docs.astral.sh/uv/) and about 15 GB of space.
The 3D view and video tools were written on an Apple silicon Mac.

```bash
uv venv --python 3.12 && uv pip install -r requirements.txt
# put door_02.bag in data/raw and its ground truth in data/gt (links below)
.venv/bin/python src/convert.py data/raw/door_02.bag data/door_02
docker run --rm -v "$PWD":/work introlab3it/rtabmap_ros:jazzy-latest \
  /work/ros/run_slam.sh /work/data/door_02 full
.venv/bin/python src/reconstruct.py data/raw/door_02.bag results/full results/recon --video
.venv/bin/python -m pytest -q
```

To repeat the time sync experiment, after the steps above:

```bash
.venv/bin/python src/sync_effect.py stamps data/raw/door_02.bag results/stamps.json
docker run --rm -v "$PWD":/work introlab3it/rtabmap_ros:jazzy-latest bash -c \
  'source /opt/ros/jazzy/setup.bash; python3 /work/ros/sync_test.py /work/results/stamps.json /work/results/pairs.json'
.venv/bin/python src/sync_effect.py measure data/raw/door_02.bag results/full \
  results/stamps.json results/pairs.json results/sync_effect.json
```

To run the website, which already includes its exported data:

```bash
cd site && npm install && npm run dev
```

To export that data again from your own run, use `src/export_web.py`.

## Credits

- Data: [M2DGR](https://github.com/SJTU-ViSYS/M2DGR) by Yin et al., sequence `door_02`,
  provided for academic use. Please download it from them.
- [RTAB-Map](https://github.com/introlab/rtabmap_ros), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- The view is inspired by Tesla's FSD v15 Reality View. That is reported to use a large
  generative model; this one only draws points that were measured.
