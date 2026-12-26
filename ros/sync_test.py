"""Feed real camera and LiDAR stamps to ROS's ApproximateTimeSynchronizer and log its pairs.

usage (inside the container): sync_test.py stamps.json pairs.json
Messages arrive in the order the robot received them, so the matcher faces the real delays.
"""
import json
import sys
from types import SimpleNamespace

from builtin_interfaces.msg import Time
from message_filters import ApproximateTimeSynchronizer, SimpleFilter

# name: (queue size, slop in seconds, stamp to use, keep every Nth camera frame)
SETUPS = {
    "good": (10, 0.05, "sensor", 1),
    "stamped_on_arrival": (10, 0.05, "arrival", 1),
    "loose_slop": (10, 0.5, "sensor", 1),
    "loose_slop_slow_camera": (10, 0.5, "sensor", 8),
    "tiny_slop": (10, 0.002, "sensor", 1),
}


def main(src, dst):
    data = json.load(open(src))
    out = {}
    for name, (queue, slop, use, nth) in SETUPS.items():
        lidar, cam = SimpleFilter(), SimpleFilter()
        sync = ApproximateTimeSynchronizer([lidar, cam], queue, slop)
        pairs = []
        sync.registerCallback(lambda a, b: pairs.append((a.i, b.i)))
        events = [(r, 0, i, s) for i, (s, r) in enumerate(data["lidar"])]
        events += [(r, 1, i, s) for i, (s, r) in enumerate(data["camera"]) if i % nth == 0]
        for r, which, i, s in sorted(events):
            t = s if use == "sensor" else r
            sec = int(t)
            head = SimpleNamespace(stamp=Time(sec=sec, nanosec=int((t - sec) * 1e9)))
            (cam if which else lidar).signalMessage(SimpleNamespace(header=head, i=i))
        out[name] = dict(queue=queue, slop=slop, stamp=use, every_nth_camera=nth, pairs=pairs)
        print(name, "pairs", len(pairs), "of", len(data["lidar"]))
    json.dump(out, open(dst, "w"))


main(*sys.argv[1:])
