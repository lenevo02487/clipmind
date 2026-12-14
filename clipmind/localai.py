"""Our own local AI brain — a small open-source LLM on your machine.

Opus Clip runs its own AI (ClipAnything) on its servers and charges
monthly. clipmind runs its own AI on YOUR computer: a small open-source
instruct model (Qwen2.5-3B-Instruct, Apache-2.0) in GGUF format via
llama.cpp. No API key, no cloud, no uploads, zero cost — ever.

Setup (one time):
    pip install llama-cpp-python
    # download the model (~1.9 GB) into models/ :
    curl -L -o models/qwen2.5-3b-instruct-q4_k_m.gguf \
      https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf

Or point CLIPMIND_MODEL at any GGUF instruct model you already have.
Without a model, clipmind falls back to the signal-scoring brain
(brain.py), so the tool always works.

The LLM reads the timestamped transcript and picks moments + hooks +
virality scores as JSON, exactly like the optional Gemini mode — except
nothing leaves the machine. When both engines run, the final score is
the average of the LLM score and the brain's signal score for the
overlapping window: the LLM judges meaning, the brain judges energy.
"""
from __future__ import annotations

import importlib.util
import os
import time

from . import gemini
from .highlights import Clip, Word

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "models")
DEFAULT_MODEL_FILE = "qwen2.5-3b-instruct-q4_k_m.gguf"
# Rough char budget per prompt chunk so transcript + reply fit n_ctx=8192.
_CHUNK_CHARS = 16000

_LLM = None
LAST_INFERENCE_SECONDS: float | None = None


def find_model() -> str | None:
    """Locate the GGUF model: $CLIPMIND_MODEL, else models/*.gguf."""
    env = os.environ.get("CLIPMIND_MODEL")
    if env and os.path.exists(env):
        return env
    default = os.path.join(MODEL_DIR, DEFAULT_MODEL_FILE)
    if os.path.exists(default):
        return default
    if os.path.isdir(MODEL_DIR):
        ggufs = sorted(f for f in os.listdir(MODEL_DIR)
                       if f.endswith(".gguf"))
        if ggufs:
            return os.path.join(MODEL_DIR, ggufs[0])
    return None


def _llama_available() -> bool:
    return importlib.util.find_spec("llama_cpp") is not None


def available() -> bool:
    """True when both the engine (llama-cpp-python) and a model exist."""
    return _llama_available() and find_model() is not None


def _load_llm():
    """Lazily load the model once (mmap, CPU, modest thread count)."""
    global _LLM
    if _LLM is None:
        from llama_cpp import Llama
        path = find_model()
        if not path:
            raise RuntimeError(
                "no local AI model found — download one into models/ "
                "(see clipmind/localai.py) or set CLIPMIND_MODEL")
        _LLM = Llama(model_path=path, n_ctx=8192,
                     n_threads=max(1, min(4, (os.cpu_count() or 2) - 1)),
                     verbose=False)
    return _LLM


def _generate(prompt: str) -> str:
    """One chat completion; returns the model's text. Raises on error."""
    llm = _load_llm()
    out = llm.create_chat_completion(
        messages=[
            {"role": "system",
             "content": "You are an expert short-form video editor. "
                        "Reply with ONLY a JSON array, no markdown, "
                        "no explanation."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2, max_tokens=1024,
        response_format={"type": "json_object"})
    return out["choices"][0]["message"]["content"] or ""


def _chunks(words: list[Word]) -> list[list[Word]]:
    """Split words so each chunk's transcript fits the context window."""
    chunks, cur, chars = [], [], 0
    for line_words in _sentence_groups(words):
        line_len = sum(len(w.text) + 1 for w in line_words) + 16
        if cur and chars + line_len > _CHUNK_CHARS:
            chunks.append(cur)
            cur, chars = [], 0
        cur.extend(line_words)
        chars += line_len
    if cur:
        chunks.append(cur)
    return chunks or [words]


def _sentence_groups(words: list[Word]) -> list[list[Word]]:
    from .highlights import split_sentences
    return split_sentences(words)


def _blend(clips: list[Clip], brain_clips: list[Clip]) -> list[Clip]:
    """Average LLM score with the overlapping brain score, when present."""
    for c in clips:
        best = None
        for b in brain_clips:
            overlap = min(c.end, b.end) - max(c.start, b.start)
            if overlap > 0 and (best is None or overlap > best[0]):
                best = (overlap, b)
        if best is not None:
            ai_score = c.score
            c.score = round((ai_score + best[1].score) / 2, 1)
            c.reasons.append(
                f"score = avg(local-ai {ai_score:.0f}, "
                f"brain {best[1].score:.0f})")
    clips.sort(key=lambda c: c.score, reverse=True)
    return clips


def pick_clips(words: list[Word], top_n: int = 5, min_dur: float = 15.0,
               max_dur: float = 60.0,
               brain_clips: list[Clip] | None = None) -> list[Clip]:
    """Ask the local LLM for the best moments. Raises on any failure."""
    global LAST_INFERENCE_SECONDS
    started = time.time()
    clips: list[Clip] = []
    for chunk in _chunks(words):
        prompt = gemini.build_prompt(chunk, top_n, min_dur, max_dur)
        prompt += ('\n\nReturn a JSON object exactly like: '
                   '{"clips": [{"start": 12.5, "end": 41.0, "score": 87, '
                   '"hook": "NOBODY EXPECTED THIS", '
                   '"reason": "one short line"}]}')
        text = _generate(prompt)
        clips.extend(gemini.parse_picks(text, words, top_n, min_dur,
                                        max_dur, label="local-ai"))
    LAST_INFERENCE_SECONDS = time.time() - started
    # Dedupe overlaps across chunks, keep highest scores.
    clips.sort(key=lambda c: c.score, reverse=True)
    picked: list[Clip] = []
    for c in clips:
        if any(c.start < q.end and q.start < c.end for q in picked):
            continue
        picked.append(c)
        if len(picked) >= top_n:
            break
    if not picked:
        raise ValueError("local AI returned no usable clips")
    if brain_clips:
        picked = _blend(picked, brain_clips)
    return picked
