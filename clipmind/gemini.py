"""Optional Gemini-powered highlight picking.

If GEMINI_API_KEY is set, the timestamped transcript goes to Gemini
(free tier via Google AI Studio) which picks the best moments, writes
hooks, and assigns virality scores as structured JSON. Without a key —
or if the call fails — clipmind falls back to the local heuristic scorer,
so the tool always works 100% free and offline.

Get a free key: https://aistudio.google.com/apikey
Then:  export GEMINI_API_KEY=your-key
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from .highlights import Clip, Word, sanitize_hook, split_sentences

DEFAULT_MODEL = "gemini-2.5-flash"
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY"))


def transcript_lines(words: list[Word]) -> str:
    """Sentence-level timestamped transcript (keeps the prompt compact)."""
    lines = []
    for sent in split_sentences(words):
        text = " ".join(w.text for w in sent)
        lines.append(f"[{sent[0].start:.1f}-{sent[-1].end:.1f}] {text}")
    return "\n".join(lines)


def build_prompt(words: list[Word], top_n: int, min_dur: float,
                 max_dur: float) -> str:
    return f"""You are an expert short-form video editor (YouTube Shorts / Reels / TikTok).
Below is a timestamped transcript of a long video. Pick the {top_n} best
standalone clip moments that would perform well as vertical shorts.

Rules:
- Each clip {min_dur:.0f}-{max_dur:.0f} seconds, starting and ending at sentence boundaries.
- Clips must not overlap.
- Prefer strong hooks in the first 3 seconds, emotion, surprise, story
  payoffs, quotable lines, questions answered.
- The hook is a punchy on-screen title, max 7 words, ALL CAPS.
- Score = virality potential 0-100, be honest and spread the scores.

Reply with ONLY a JSON array, no markdown:
[{{"start": 12.5, "end": 41.0, "score": 87, "hook": "NOBODY EXPECTED THIS", "reason": "one short line"}}]

Transcript:
{transcript_lines(words)}"""


def call_gemini(prompt: str, model: str | None = None,
                timeout: float = 60.0) -> str:
    """One generateContent call; returns the model's text. Raises on error."""
    key = os.environ["GEMINI_API_KEY"]
    model = model or os.environ.get("GEMINI_MODEL", DEFAULT_MODEL)
    body = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json",
                             "temperature": 0.4},
    }).encode()
    req = urllib.request.Request(
        f"{API_BASE}/{model}:generateContent", data=body,
        headers={"Content-Type": "application/json",
                 "x-goog-api-key": key})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.load(resp)
    return data["candidates"][0]["content"]["parts"][0]["text"]


def parse_picks(text: str, words: list[Word], top_n: int,
                min_dur: float, max_dur: float,
                label: str = "gemini") -> list[Clip]:
    """Parse an LLM's JSON into validated, word-snapped, non-overlap clips."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        picks = json.loads(text)
    except json.JSONDecodeError:
        # Small local models add chatter / trailing commas: extract the
        # outermost array or object and repair trailing commas.
        import re
        start = min([i for i in (text.find("["), text.find("{"))
                     if i >= 0], default=-1)
        end = max(text.rfind("]"), text.rfind("}"))
        if start < 0 or end <= start:
            raise
        snippet = re.sub(r",\s*([}\]])", r"\1", text[start:end + 1])
        picks = json.loads(snippet)
    if isinstance(picks, dict):
        picks = picks.get("clips", [])
    total_end = words[-1].end if words else 0.0

    clips: list[Clip] = []
    for p in picks:
        try:
            start, end = float(p["start"]), float(p["end"])
            score = float(p.get("score", 50))
        except (KeyError, TypeError, ValueError):
            continue
        start = max(0.0, start)
        end = min(total_end, end)
        if end - start > max_dur:
            end = start + max_dur
        if end - start < min_dur:
            end = min(total_end, start + min_dur)
        win = [w for w in words if start - 0.01 <= w.start < end]
        if not win or end - start < 3:
            continue
        # Snap to actual word boundaries.
        start, end = win[0].start, win[-1].end
        # Small LLMs invent hook words ("SURPRISE DIABAND") or emit a
        # single word ("WHAT"); validate against the transcript.
        hook = sanitize_hook(str(p.get("hook", "")), win)
        reason = str(p.get("reason", "")).strip()
        clips.append(Clip(start=start, end=end,
                          score=round(min(100.0, max(0.0, score)), 1),
                          hook=hook or "WATCH THIS", words=win,
                          reasons=[f"{label}: {reason}"] if reason
                          else [f"{label} pick"]))

    clips.sort(key=lambda c: c.score, reverse=True)
    picked: list[Clip] = []
    for c in clips:
        if any(c.start < q.end and q.start < c.end for q in picked):
            continue
        picked.append(c)
        if len(picked) >= top_n:
            break
    return picked


def pick_clips(words: list[Word], top_n: int = 5, min_dur: float = 15.0,
               max_dur: float = 60.0) -> list[Clip]:
    """Ask Gemini for the best moments. Raises on any failure."""
    prompt = build_prompt(words, top_n, min_dur, max_dur)
    text = call_gemini(prompt)
    clips = parse_picks(text, words, top_n, min_dur, max_dur)
    if not clips:
        raise ValueError("Gemini returned no usable clips")
    return clips
