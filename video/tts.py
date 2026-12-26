"""Make the voiceover with Gemini text to speech, one WAV per scene.

usage: tts.py            (reads GEMINI_API_KEY from .env, never prints it)
Scenes whose text has not changed are skipped, so if the free limit stops it, run it again.
"""
import base64
import hashlib
import json
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).parents[1]
OUT = ROOT / "results/voice"
MODEL, VOICE = "gemini-3.8-flash-lite-tts", "Fenrir"
STYLE = "friendly, warm and relaxed, like showing a friend something you built"


def key():
    f = ROOT / ".env"
    for line in f.read_text().splitlines() if f.exists() else []:
        name, _, value = line.partition("=")
        if name.strip() == "GEMINI_API_KEY" and value.strip():
            return value.strip().strip("\"'")
    sys.exit("Add your key to .env as GEMINI_API_KEY=... (get one at https://aistudio.google.com/apikey)")


def speak(text, k, voice=VOICE):
    body = {"model": MODEL,
            "input": [{"type": "user_input", "content": [{
                "type": "text", "text": text,
                "annotations": [{"type": "speech_metadata", "style": STYLE}]}]}],
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": [{"voice": voice}]}}
    req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/interactions",
                                 json.dumps(body).encode(),
                                 {"x-goog-api-key": k, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"Gemini refused the request ({e.code}): {e.read().decode()[:400]}")
    stack = [res]  # find the audio wherever the response nests it
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if isinstance(x.get("data"), str) and len(x["data"]) > 1000:
                return base64.b64decode(x["data"])
            stack += x.values()
        elif isinstance(x, list):
            stack += x
    sys.exit("No audio in the response")


def scene(s, k):
    tag = hashlib.sha256((MODEL + VOICE + STYLE + s["say"]).encode()).hexdigest()[:10]
    f = OUT / f"{s['id']}_{tag}.wav"
    if not f.exists():
        audio = speak(s["say"], k)  # keep the old take until the new one arrives
        for old in OUT.glob(f"{s['id']}_*.wav"):
            old.unlink()
        f.write_bytes(audio)
    return f"{f.name} {f.stat().st_size}"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    k = key()
    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(lambda s: scene(s, k), json.load(open(ROOT / "video/script.json"))):
            print(line)
