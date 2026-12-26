"""ROS 1 bag to a small ROS 2 bag with only the topics SLAM needs.

usage: convert.py in.bag out_folder [max_megabytes]
"""
import sys
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_typestore

import bag
from fusion import REALSENSE as CAM

KEEP = {bag.LIDAR, bag.COLOR, "/camera/imu"}
ros2 = get_typestore(Stores.ROS2_JAZZY)


def camera_info(stamp_msg):
    T = ros2.types
    P = np.hstack([CAM.K, np.zeros((3, 1))])
    roi = T["sensor_msgs/msg/RegionOfInterest"](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False)
    head = T["std_msgs/msg/Header"](
        stamp=T["builtin_interfaces/msg/Time"](sec=stamp_msg.header.stamp.sec, nanosec=stamp_msg.header.stamp.nanosec),
        frame_id=stamp_msg.header.frame_id)
    return T["sensor_msgs/msg/CameraInfo"](
        header=head, height=CAM.height, width=CAM.width, distortion_model="plumb_bob",
        d=np.append(CAM.dist, 0.0), k=CAM.K.ravel(), r=np.eye(3).ravel(), p=P.ravel(),
        binning_x=0, binning_y=0, roi=roi)


def main(src, dst, limit=None):
    if Path(dst).exists():
        sys.exit(f"{dst} already exists")
    count, frames = {}, {}
    with Writer(dst, version=9) as out:
        conns = {}
        info = out.add_connection("/camera/color/camera_info", "sensor_msgs/msg/CameraInfo", typestore=ros2)
        for topic, kind, t, raw in bag.read(src, KEEP, limit):
            if topic not in conns:
                conns[topic] = out.add_connection(topic, kind, typestore=ros2)
            ns = int(round(t * 1e9))
            out.write(conns[topic], ns, ros2.ros1_to_cdr(raw, kind))
            count[topic] = count.get(topic, 0) + 1
            if topic == bag.COLOR or topic not in frames:
                m = bag.decode(kind, raw)
                frames[topic] = m.header.frame_id
                if topic == bag.COLOR:
                    out.write(info, ns, ros2.serialize_cdr(camera_info(m), "sensor_msgs/msg/CameraInfo"))
    for topic in count:
        print(topic, count[topic], "frame:", frames[topic])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(float(sys.argv[3]) * 1e6) if len(sys.argv) > 3 else None)
