"""Benchmark: Python vs Rust core (brain scoring + caption generation).

Datasets:
  1. Demo transcript — cached Whisper output for the 3-min demo video
     (492 words) if present, else a synthetic stand-in of the same size.
  2. Synthetic 10,000-word transcript (~1 hour of speech).

Rust numbers are end-to-end: process spawn + JSON in/out included,
exactly what the Python CLI pays. Python numbers call the functions
directly. Median of N runs.

Run: .venv/bin/python benchmarks/bench_core.py
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from clipmind import brain, captions, rustcore  # noqa: E402
from clipmind.highlights import Word, split_sentences  # noqa: E402

REPEATS = 15

SENTENCES = [
    "Why does nobody tell you this secret about money?",
    "Ruko, ye sach koi nahi batata, paisa ka raaz suno!",
    "We lost 40 lakh in six months and I was scared every day.",
    "Then everything changed and revenue grew 300 percent, amazing!",
    "The office routine is simple, meetings in the morning, work after.",
    "क्यों डर सबसे बड़ा दुश्मन है? सच यही है, कभी मत रुको।",
    "I was shocked, 9 out of 10 people quit before day 100!",
    "Anyway let us move to the next topic of the podcast now.",
    "Never stop, always keep going, that is the real truth.",
    "Thanks for listening, see you in the next episode everyone.",
]


def synthetic_words(n_words: int) -> list[Word]:
    words, t, i = [], 0.0, 0
    while len(words) < n_words:
        for tok in SENTENCES[i % len(SENTENCES)].split():
            words.append(Word(tok, t, t + 0.35))
            t += 0.4
        i += 1
    return words[:n_words]


def demo_words() -> list[Word] | None:
    for path in sorted(glob.glob("/tmp/clipmind/transcript-*.json")):
        data = json.load(open(path))
        if 400 <= len(data) <= 600:
            return [Word(**d) for d in data]
    return None


def segments_of(words):
    return [{"start": s[0].start, "end": s[-1].end,
             "text": " ".join(w.text for w in s)}
            for s in split_sentences(words)]


def bench(label, words):
    segs = segments_of(words)
    energy = [0.3 + 0.6 * ((i * 37) % 10) / 10 for i in range(int(words[-1].end) + 1)]
    binary = rustcore.find_binary()

    def py_score():
        return brain.extract_viral_clips(segs, energy, top_n=5,
                                         min_dur=15, max_dur=60)

    def rs_score():
        payload = json.dumps({"op": "score", "segments": segs,
                              "energy": energy, "hop": 1.0, "top_n": 5,
                              "min_dur": 15, "max_dur": 60})
        out = subprocess.run([binary], input=payload, capture_output=True,
                             text=True)
        return json.loads(out.stdout)["clips"]

    clips = py_score()
    clip_words = [[w for w in words if c["start"] <= w.start < c["end"]]
                  for c in clips]

    def py_captions():
        os.environ["CLIPMIND_NO_RUST"] = "1"
        try:
            return [captions.build_ass(w, c["start"], style="beast")
                    for w, c in zip(clip_words, clips)]
        finally:
            del os.environ["CLIPMIND_NO_RUST"]

    def rs_captions():
        # One batched Rust call for all clips, as the CLI does.
        return captions.build_ass_batch([
            {"words": w, "clip_start": c["start"], "style": "beast"}
            for w, c in zip(clip_words, clips)])

    def median_ms(fn):
        times = []
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            fn()
            times.append((time.perf_counter() - t0) * 1000)
        return statistics.median(times)

    rows = []
    for name, py_fn, rs_fn in (("brain scoring", py_score, rs_score),
                               ("captions (5 clips)", py_captions,
                                rs_captions)):
        py_ms, rs_ms = median_ms(py_fn), median_ms(rs_fn)
        rows.append((name, py_ms, rs_ms, py_ms / rs_ms if rs_ms else 0))
    print(f"\n{label}: {len(words)} words, {len(segs)} segments, "
          f"median of {REPEATS}")
    print(f"{'task':<22}{'python':>12}{'rust':>12}{'speedup':>10}")
    for name, py_ms, rs_ms, speedup in rows:
        print(f"{name:<22}{py_ms:>10.2f}ms{rs_ms:>10.2f}ms{speedup:>9.1f}x")
    return rows


def main():
    if not rustcore.available():
        print("clipmind-core binary not found — build it first:\n"
              "  cd rust/clipmind-core && cargo build --release")
        return 1
    demo = demo_words()
    if demo:
        bench("demo transcript (cached whisper)", demo)
    else:
        bench("demo-size synthetic (no cache found)", synthetic_words(492))
    bench("synthetic long-form", synthetic_words(10_000))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
