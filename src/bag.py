"""Read a ROS 1 bag from start to end without its index, so a partial file works too."""
import bz2
import struct

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

STORE = get_typestore(Stores.ROS1_NOETIC)
LIDAR, COLOR, IMU = "/velodyne_points", "/camera/color/image_raw/compressed", "/handsfree/imu"


def _fields(raw):
    out, i = {}, 0
    while i < len(raw):
        n = struct.unpack_from("<I", raw, i)[0]
        name, _, value = raw[i + 4:i + 4 + n].partition(b"=")
        out[name.decode()] = value
        i += 4 + n
    return out


def _records(buf):
    i = 0
    while i + 4 <= len(buf):
        n = struct.unpack_from("<I", buf, i)[0]
        head = _fields(bytes(buf[i + 4:i + 4 + n]))
        i += 4 + n
        size = struct.unpack_from("<I", buf, i)[0]
        yield head, buf[i + 4:i + 4 + size]
        i += 4 + size


def _decompress(kind, data):
    if kind == b"none":
        return data
    if kind == b"bz2":
        return bz2.decompress(data)
    import lz4.frame
    return lz4.frame.decompress(data)


def read(path, topics=None, max_bytes=None):
    """Yield (topic, type, receive time, raw bytes). Stops cleanly at a cut-off end."""
    conns = {}
    with open(path, "rb") as f:
        assert f.readline().startswith(b"#ROSBAG V2.0"), "not a ROS 1 bag"
        while max_bytes is None or f.tell() < max_bytes:
            raw = f.read(4)
            if len(raw) < 4:
                return
            head = _fields(f.read(struct.unpack("<I", raw)[0]))
            size = struct.unpack("<I", f.read(4))[0]
            if head.get("op") != b"\x05":  # only chunks hold messages
                f.seek(size, 1)
                continue
            data = f.read(size)
            if len(data) < size:
                return
            for h, body in _records(memoryview(_decompress(head["compression"], data))):
                cid = struct.unpack("<I", h["conn"])[0]
                if h["op"] == b"\x07":
                    kind = _fields(bytes(body))["type"].decode().replace("/", "/msg/")
                    conns[cid] = (h["topic"].decode(), kind)
                elif h["op"] == b"\x02":
                    topic, kind = conns[cid]
                    if topics is None or topic in topics:
                        s, ns = struct.unpack("<II", h["time"])
                        yield topic, kind, s + ns * 1e-9, bytes(body)


def decode(kind, raw):
    return STORE.deserialize_ros1(raw, kind)


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def cloud(msg):
    """PointCloud2 to a structured array with its named fields."""
    kinds = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}
    dt = np.dtype({"names": [f.name for f in msg.fields],
                   "formats": [kinds[f.datatype] for f in msg.fields],
                   "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})
    pts = np.frombuffer(msg.data.tobytes(), dt)
    return pts[np.isfinite(pts["x"]) & (np.abs(pts["x"]) + np.abs(pts["y"]) > 0.5)]


def image(msg):
    return cv2.imdecode(np.asarray(msg.data, np.uint8), cv2.IMREAD_COLOR)
