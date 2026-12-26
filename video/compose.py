"""Edit the demo video from script.json: clips, captions and voice.

usage: compose.py out.mp4 [--only SCENE_ID]
A scene lasts as long as its voice file, or an estimate from its words if there is none.
"""
import argparse
import json
import subprocess
import tempfile
import wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).parents[1]
W, H, FPS = 1920, 1080, 30
BG = (9, 11, 15)


def font(size, bold=False):
    return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size, index=1 if bold else 0)


class Clip:
    """Read a video at any speed; holds the last frame if it runs out."""

    def __init__(self, src, start, speed):
        self.v = cv2.VideoCapture(str(ROOT / src))
        self.fps = self.v.get(cv2.CAP_PROP_FPS)
        self.v.set(cv2.CAP_PROP_POS_FRAMES, int(start * self.fps))
        self.speed, self.read, self.frame = speed, 0, None

    def at(self, t):
        want = int(t * self.speed * self.fps) + 1
        while self.read < want:
            ok, f = self.v.read() if self.read == want - 1 else (self.v.grab(), None)
            self.read += 1
            if ok and f is not None:
                self.frame = f[..., ::-1]
            if not ok:
                break
        return self.frame


def fit(frame, box):
    """Scale to cover the box, cropping the middle."""
    x, y, w, h = box
    k = max(w / frame.shape[1], h / frame.shape[0])
    f = cv2.resize(frame, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    a, b = (f.shape[0] - h) // 2, (f.shape[1] - w) // 2
    return f[a:a + h, b:b + w]


def text_layer(s):
    """Fixed text for a scene, drawn once."""
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for t in s.get("text", []):
        f = font(t.get("size", 40), t.get("bold", False))
        x, y = t["at"]
        if t.get("plate"):
            l, u, r, b = d.multiline_textbbox((x, y), t["say"], font=f, spacing=14)
            d.rounded_rectangle((l - 18, u - 12, r + 18, b + 12), 10, fill=(9, 11, 15, 205))
        d.multiline_text((x, y), t["say"], font=f, fill=tuple(t.get("color", (239, 239, 239))), spacing=14)
    return np.asarray(im).astype(np.float32)


def captions(say, dur):
    """Split narration into short lines, timed by length."""
    words, lines, cur = say.split(), [], ""
    for w in words:
        cur = f"{cur} {w}".strip()
        if len(cur) > 62 or (w[-1] in ".?!" and len(cur) > 12):
            lines.append(cur)
            cur = ""
    if cur:
        lines.append(cur)
    n, t, out = sum(map(len, lines)), 0.0, []
    for x in lines:
        out.append((t, t + dur * len(x) / n, x))
        t = out[-1][1]
    return out


def caption_layer(line):
    im = Image.new("RGBA", (W, 90), (0, 0, 0, 0))
    d, f = ImageDraw.Draw(im), font(38)
    w = d.textlength(line, font=f)
    d.rounded_rectangle(((W - w) / 2 - 24, 8, (W + w) / 2 + 24, 74), 12, fill=(9, 11, 15, 215))
    d.text((W / 2, 41), line, font=f, fill=(239, 239, 239), anchor="mm")
    return np.asarray(im).astype(np.float32)


def blend(base, layer, y=0, a=1.0):
    k = layer[..., 3:] / 255 * a
    part = base[y:y + layer.shape[0]]
    part[:] = part * (1 - k) + layer[..., :3] * k


def voice(s):
    return next(iter((ROOT / "results/voice").glob(f"{s['id']}_*.wav")), None)


def render(job):
    """Draw one scene to its own silent file. Returns its length in seconds."""
    s, dst = job
    wav = voice(s)
    if wav:
        with wave.open(str(wav)) as w:
            talk = w.getnframes() / w.getframerate()
    else:
        talk = len(s["say"].split()) / 2.5
    dur = round((talk + 0.9) * FPS) / FPS
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                           "-r", str(FPS), "-i", "-", "-c:v", "h264_videotoolbox", "-b:v", "8M", "-pix_fmt", "yuv420p",
                           str(dst)], stdin=subprocess.PIPE)
    clips = [(Clip(c["src"], c.get("start", 0), c.get("speed", 1)), c.get("box", [0, 0, W, H])) for c in s.get("clips", [])]
    still = np.asarray(Image.open(ROOT / s["image"]).convert("RGB").resize((W, H))) if "image" in s else None
    fixed, caps = text_layer(s), [(b + 0.35, e + 0.35, caption_layer(x)) for b, e, x in captions(s["say"], talk)]
    for n in range(round(dur * FPS)):
        t = n / FPS
        fr = np.full((H, W, 3), BG, np.float32)
        if still is not None:
            fr[:] = still
        for c, box in clips:
            x, y, w, h = box
            fr[y:y + h, x:x + w] = fit(c.at(t), box)
        blend(fr, fixed, 0, min(1, t / 0.4))
        for b, e, layer in caps:
            if b <= t < e:
                blend(fr, layer, 960)
        fr *= min(1, t / 0.25 + 0.05, (dur - t) / 0.25)
        ff.stdin.write(fr.clip(0, 255).astype(np.uint8).tobytes())
    ff.stdin.close()
    ff.wait()
    return dur


def main(a):
    scenes = [s for s in json.load(open(ROOT / "video/script.json")) if not a.only or s["id"] == a.only]
    with tempfile.TemporaryDirectory() as tmp:
        parts = [Path(tmp) / f"{i:02d}.mp4" for i in range(len(scenes))]
        with ProcessPoolExecutor(4) as pool:
            durs = list(pool.map(render, zip(scenes, parts)))
        (Path(tmp) / "list.txt").write_text("".join(f"file '{p}'\n" for p in parts))
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{tmp}/list.txt"]
        clock, mix, n = 0.0, "", 0
        for s, d in zip(scenes, durs):
            wav = voice(s)
            if wav:
                n += 1
                cmd += ["-i", str(wav)]
                mix += f"[{n}:a]aresample=48000,adelay={int((clock + 0.35) * 1000)}:all=1[v{n}];"
            print(f"{s['id']}: {d:.1f}s {'voice' if wav else 'no voice yet'}")
            clock += d
        if n:
            mix += "".join(f"[v{i + 1}]" for i in range(n)) + f"amix={n}:normalize=0,loudnorm=I=-16:TP=-1.5[a]"
            cmd += ["-filter_complex", mix, "-map", "0:v", "-map", "[a]", "-c:a", "aac", "-b:a", "192k"]
        subprocess.run(cmd + ["-c:v", "copy", "-movflags", "+faststart", a.out], check=True)
    print(f"total {clock:.1f}s -> {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--only")
    main(ap.parse_args())
