"""Local transcription with faster-whisper (CPU, int8, word timestamps).

Transcript is cached as JSON next to the output so re-runs are instant.
No API keys, no network after the one-time model download.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile

from .highlights import Word


def extract_wav(video: str, wav_path: str) -> str:
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", video,
         "-vn", "-ac", "1", "-ar", "16000", wav_path],
        check=True)
    return wav_path


def _cache_path(video: str, model: str, cache_dir: str) -> str:
    st = os.stat(video)
    key = hashlib.sha1(
        f"{os.path.abspath(video)}:{st.st_size}:{int(st.st_mtime)}:{model}"
        .encode()).hexdigest()[:16]
    return os.path.join(cache_dir, f"transcript-{key}.json")


def transcribe(video: str, model_size: str = "base",
               cache_dir: str | None = None,
               language: str | None = None) -> list[Word]:
    cache_dir = cache_dir or os.path.join(tempfile.gettempdir(), "clipmind")
    os.makedirs(cache_dir, exist_ok=True)
    cache = _cache_path(video, model_size, cache_dir)
    if os.path.exists(cache):
        data = json.load(open(cache))
        return [Word(**d) for d in data]

    import numpy as np
    from faster_whisper import WhisperModel  # heavy import, keep lazy

    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1",
         "-ar", "16000", "-f", "s16le", "-"],
        check=True, capture_output=True).stdout
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _info = model.transcribe(
        audio, word_timestamps=True, language=language,
        vad_filter=True, beam_size=1)
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append(Word(text=text, start=float(w.start),
                                  end=float(w.end)))
    json.dump([w.__dict__ for w in words], open(cache, "w"))
    return words


def audio_energy(video: str, hop: float = 0.5) -> list[float]:
    """RMS energy per `hop` seconds, normalised 0-1.

    Rust core computes it from the WAV when present; numpy otherwise —
    same math either way."""
    from . import rustcore

    with tempfile.TemporaryDirectory() as td:
        wav = extract_wav(video, os.path.join(td, "audio.wav"))
        rust = rustcore.run({"op": "energy", "wav_path": wav, "hop": hop})
        if rust is not None and rust.get("energy") is not None:
            return [float(x) for x in rust["energy"]]
        import numpy as np

        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", wav, "-f", "s16le", "-"],
            check=True, capture_output=True).stdout
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    per = int(16000 * hop)
    if len(samples) < per:
        return [float(np.sqrt(np.mean(samples ** 2)))] if len(samples) else []
    n = len(samples) // per
    frames = samples[:n * per].reshape(n, per)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    peak = float(rms.max()) or 1.0
    return [float(x / peak) for x in rms]


def scene_changes(video: str, threshold: float = 0.4) -> list[float]:
    """Scene-cut timestamps via ffmpeg scene detection."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-i", video,
         "-filter:v", f"select='gt(scene,{threshold})',showinfo",
         "-f", "null", "-"],
        capture_output=True, text=True)
    times = []
    for line in proc.stderr.splitlines():
        if "showinfo" in line and "pts_time:" in line:
            try:
                times.append(float(line.split("pts_time:")[1].split()[0]))
            except (ValueError, IndexError):
                pass
    return times


def probe(video: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-show_entries",
         "format=duration", "-of", "json", video],
        check=True, capture_output=True, text=True).stdout
    data = json.loads(out)
    stream = data["streams"][0]
    return {"width": int(stream["width"]), "height": int(stream["height"]),
            "duration": float(data["format"]["duration"])}
