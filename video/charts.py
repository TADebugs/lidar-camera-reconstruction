"""Result charts for the video and README, drawn from the measured JSON files."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[1]
BG, INK, SOFT, GRID, BAR = "#191919", "#efefef", "#9c9c9c", "#333333", "#338ced"
plt.rcParams["font.family"] = ["Helvetica Neue", "Arial", "DejaVu Sans"]


def bars(rows, title, sub, unit, dst):
    """rows: (label, small note, value or None, text beside the bar)"""
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=BG)
    ax = fig.add_axes([0.30, 0.22, 0.50, 0.53], facecolor=BG)
    top = max(r[2] for r in rows if r[2] is not None)
    for i, (name, note, v, text) in enumerate(rows):
        ax.barh(-i, v or 0, height=0.42, color=BAR, zorder=3)
        ax.text((v or 0) + top * 0.015, -i, text, va="center", color=INK, fontsize=27, weight="bold")
        ax.text(-0.02, -i + 0.1, name, transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK, fontsize=25)
        ax.text(-0.02, -i - 0.24, note, transform=ax.get_yaxis_transform(), ha="right", va="center", color=SOFT, fontsize=17)
    ax.set_xlim(0, top * 1.16)
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=SOFT, labelsize=17, length=0)
    ax.grid(axis="x", color=GRID, lw=1, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel(unit, color=SOFT, fontsize=19, labelpad=14)
    fig.text(0.06, 0.88, title, color=INK, fontsize=42, weight="bold")
    fig.text(0.06, 0.82, sub, color=SOFT, fontsize=23)
    fig.savefig(dst, facecolor=BG)
    plt.close(fig)


def sync():
    r = json.load(open(ROOT / "results/sync_effect.json"))
    names = [("good", "Good setup", "sensor time, slop 50 ms"),
             ("stamped_on_arrival", "Wrong timestamps", "arrival time, slop 50 ms"),
             ("loose_slop", "Slop too loose", "sensor time, slop 500 ms")]
    bars([(n, note, r[k]["points_over_10px_pct"], f"{r[k]['points_over_10px_pct']:g}%   {r[k]['matched']:,} pairs") for k, n, note in names],
         "Bad time sync paints the wrong color", "Points colored from more than 10 pixels away. The worst setup made the most pairs.",
         "% of LiDAR points in the camera view", ROOT / "results/media/chart_sync.png")


def drift():
    r = json.load(open(ROOT / "results/eval_drift.json"))
    names = [("full", "Both sensors healthy", "LiDAR + IMU"), ("lidar_only", "No IMU", "LiDAR alone"),
             ("imu_bias", "IMU drifting", "false turn of 3 degrees per second"),
             ("blackout_imu", "LiDAR drops out", "3 s of every 15 s, IMU helping"),
             ("blackout_lidar_only", "LiDAR drops out, no IMU", "3 s of every 15 s")]
    rows = [(n, note, r[k]["rmse_m"], f"{r[k]['rmse_m']:.2f} m") for k, n, note in names if k in r]
    bars(rows, "Which failure hurts the path most?", f"Average distance from laser tracker ground truth over {r['full']['distance_m']:.0f} m",
         "path error (m, RMSE)", ROOT / "results/media/chart_drift.png")


if __name__ == "__main__":
    (ROOT / "results/media").mkdir(exist_ok=True, parents=True)
    sync()
    if (ROOT / "results/eval_drift.json").exists():
        drift()
