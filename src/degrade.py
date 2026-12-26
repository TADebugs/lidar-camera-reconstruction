"""Make damaged copies of the recording to test SLAM when a sensor misbehaves.

usage: degrade.py in_folder out_folder blackout|imu_bias
blackout: the LiDAR goes silent for 3 s out of every 15 s
imu_bias: the turn sensor reports 3 degrees per second of turning that is not there
"""
import sys

import numpy as np
from rosbags.rosbag2 import Reader, Writer
from rosbags.typesys import Stores, get_typestore

ros2 = get_typestore(Stores.ROS2_JAZZY)


def main(src, dst, how):
    lost = kept = 0
    with Reader(src) as r, Writer(dst, version=9) as w:
        use = [c for c in r.connections if c.topic in ("/velodyne_points", "/camera/imu")]
        out = {c.id: w.add_connection(c.topic, c.msgtype, typestore=ros2) for c in use}
        t0 = r.start_time
        for c, t, raw in r.messages(connections=use):
            s = (t - t0) * 1e-9
            if how == "blackout" and c.topic == "/velodyne_points" and s > 12 and s % 15 >= 12:
                lost += 1
                continue
            if how == "imu_bias" and c.topic == "/camera/imu":
                m = ros2.deserialize_cdr(raw, c.msgtype)
                m.angular_velocity.y += np.radians(3.0)  # y points down in camera axes: heading
                raw = ros2.serialize_cdr(m, c.msgtype)
            kept += 1
            w.write(out[c.id], t, raw)
    print(how, "kept", kept, "scans removed", lost)


main(*sys.argv[1:])
