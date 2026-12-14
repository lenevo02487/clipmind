"""Ready-to-post clip descriptions + hashtags.

Template mode works always (hook + transcript + keyword hashtags).
When the local AI is in use, one extra LLM call writes all descriptions;
any failure falls back to templates. No API key, ever.
"""
from __future__ import annotations

import json
import re

from .highlights import HOOK_WORDS, Clip, clean_word

BASE_TAGS = ["#shorts", "#reels", "#viral"]

_STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "have", "has", "had",
    "was", "were", "are", "is", "it", "its", "you", "your", "they",
    "them", "then", "than", "but", "for", "not", "all", "can", "will",
    "would", "there", "their", "what", "when", "where", "which", "who",
    "how", "why", "just", "like", "into", "over", "after", "before",
    "about", "because", "really", "very", "more", "most", "some",
    "any", "only", "also", "back", "out", "get", "got", "one", "two",
    "actually", "been", "mean", "look", "yeh", "woh", "hai", "hain", "aur", "bhi", "nahi", "matlab",
    "toh", "kya", "kab", "kyun", "kaise",
}


def _hashtags(clip: Clip, limit: int = 8) -> list[str]:
    """Keyword hashtags from the hook + transcript (not generic filler):
    content words scored by frequency, hook membership and hook-word
    charge, then a few platform base tags."""
    from collections import Counter

    hook_toks = {clean_word(t) for t in clip.hook.split()}
    counts: Counter = Counter()
    for w in clip.words:
        t = clean_word(w.text)
        if (len(t) >= 4 and t.isascii() and t.isalpha()
                and t not in _STOPWORDS):
            counts[t] += 1
    scored = sorted(
        counts.items(),
        key=lambda kv: (kv[1] + (2 if kv[0] in hook_toks else 0)
                        + (1 if kv[0] in HOOK_WORDS else 0)),
        reverse=True)
    tags = ["#" + t for t, _ in scored[:5]]
    for tag in BASE_TAGS:
        if tag not in tags:
            tags.append(tag)
    return tags[:limit]


def template_description(clip: Clip) -> str:
    transcript = " ".join(w.text for w in clip.words).strip()
    sentences = re.split(r"(?<=[.!?])\s+", transcript)
    body = " ".join(sentences[:2])[:220].strip()
    title = clip.hook.title() if clip.hook else "Watch This"
    lines = [f"{title} 👀", "", body, "",
             " ".join(_hashtags(clip))]
    return "\n".join(lines).strip() + "\n"


def llm_descriptions(clips: list[Clip]) -> list[str]:
    """One local-LLM call for all clips. Raises on any failure."""
    from . import localai
    items = []
    for i, c in enumerate(clips):
        transcript = " ".join(w.text for w in c.words)[:600]
        items.append(f"Clip {i + 1} hook: {c.hook}\nTranscript: {transcript}")
    prompt = (
        "Write a ready-to-post social media description for each clip "
        "below (YouTube Shorts / Reels): a punchy first line, one short "
        "sentence, then 6-8 hashtags. Reply with ONLY a JSON object "
        f'{{"descriptions": [...{len(clips)} strings...]}}, no markdown.'
        "\n\n" + "\n\n".join(items))
    text = localai._generate(prompt).strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    descs = json.loads(text)
    if isinstance(descs, dict):
        descs = descs.get("descriptions", [])
    if not isinstance(descs, list) or len(descs) != len(clips):
        raise ValueError("local AI returned wrong description count")
    out = []
    for clip, d in zip(clips, descs):
        text = str(d).strip()
        # Small models emit generic/no hashtags: top up with keyword tags.
        if text.count("#") < 3:
            text += "\n" + " ".join(_hashtags(clip))
        out.append(text + "\n")
    return out


def make_descriptions(clips: list[Clip],
                      use_llm: bool = False) -> list[str]:
    """Descriptions for all clips; LLM if asked, templates otherwise."""
    if use_llm:
        try:
            return llm_descriptions(clips)
        except Exception:  # noqa: BLE001 - templates always work
            pass
    return [template_description(c) for c in clips]
