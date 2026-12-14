"""Highlight detection + virality scoring.

Pure logic, no models: everything here works on a transcript (words with
timestamps), an audio-energy curve, and scene-change timestamps, so it is
fully unit-testable without whisper/opencv.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Words that make people stop scrolling (English + Hindi roman + Devanagari).
HOOK_WORDS = {
    "secret", "secrets", "never", "always", "stop", "why", "how", "nobody",
    "everyone", "mistake", "mistakes", "truth", "free", "money", "first",
    "best", "worst", "crazy", "insane", "wait", "look", "listen", "warning",
    "dangerous", "impossible", "finally", "actually", "literally", "shocking",
    "unbelievable", "hidden", "exposed", "banned", "illegal", "genius",
    # Hindi (roman)
    "kyun", "kaise", "kabhi", "sach", "galti", "paisa", "ruko", "dekho",
    "suno", "raaz", "khatarnak", "asli", "jhooth",
    # Hindi (Devanagari)
    "क्यों", "कैसे", "कभी", "सच", "गलती", "पैसा", "रुको", "देखो", "सुनो",
    "राज़", "खतरनाक", "असली", "झूठ",
}

EMOTION_WORDS = {
    "love", "hate", "fear", "scared", "angry", "happy", "sad", "shocked",
    "amazing", "terrible", "wow", "omg", "incredible", "beautiful",
    "horrible", "excited", "afraid", "proud", "ashamed", "surprised",
    "pyaar", "dar", "gussa", "khushi", "hairaan", "badhiya", "ghatiya",
    "प्यार", "डर", "गुस्सा", "खुशी", "हैरान", "बढ़िया",
}

FILLER_WORDS = {"um", "uh", "erm", "hmm", "like", "basically", "actually",
                "matlab", "toh", "woh", "yeh"}

_SENT_END = re.compile(r"[.!?…।]\s*$")
_WORD_RE = re.compile(r"[^\wऀ-ॿ]+", re.UNICODE)


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Clip:
    start: float
    end: float
    score: float = 0.0            # virality 0-100
    hook: str = ""
    words: list = field(default_factory=list)
    reasons: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


def clean_word(text: str) -> str:
    return _WORD_RE.sub("", text).lower()


def split_sentences(words: list[Word]) -> list[list[Word]]:
    """Group words into sentences using terminal punctuation / long pauses."""
    sentences, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        gap = (words[i + 1].start - w.end) if i + 1 < len(words) else 0.0
        if _SENT_END.search(w.text) or gap > 1.2:
            sentences.append(cur)
            cur = []
    if cur:
        sentences.append(cur)
    return [s for s in sentences if s]


def _energy_stats(energy: list[float], hop: float, start: float, end: float):
    """Mean/peak of the energy curve inside [start, end)."""
    if not energy:
        return 0.0, 0.0
    i0 = max(0, int(start / hop))
    i1 = min(len(energy), max(i0 + 1, int(end / hop)))
    seg = energy[i0:i1]
    return sum(seg) / len(seg), max(seg)


def score_window(words: list[Word], energy: list[float], hop: float,
                 scenes: list[float]) -> tuple[float, list[str]]:
    """Virality score 0-100 for one candidate window + human reasons."""
    if not words:
        return 0.0, []
    start, end = words[0].start, words[-1].end
    dur = max(1.0, end - start)
    texts = [clean_word(w.text) for w in words]
    reasons = []

    # 1. Hook strength: first sentence / first 3 seconds.
    first = [clean_word(w.text) for w in words if w.start < start + 3.0]
    hook_hits = sum(1 for t in first if t in HOOK_WORDS)
    first_raw = " ".join(w.text for w in words[:8])
    hook = min(1.0, hook_hits * 0.45
               + (0.35 if "?" in first_raw else 0.0)
               + (0.25 if "!" in first_raw else 0.0)
               + (0.2 if any(ch.isdigit() for ch in first_raw) else 0.0))
    if hook_hits:
        reasons.append(f"hook words x{hook_hits}")
    if "?" in first_raw:
        reasons.append("opens with a question")

    # 2. Emotional / hook density across the whole window.
    emo = sum(1 for t in texts if t in EMOTION_WORDS or t in HOOK_WORDS)
    density = min(1.0, emo / max(1.0, dur) * 2.5)
    if emo >= 3:
        reasons.append(f"{emo} charged words")

    # 3. Questions + exclamations + numbers anywhere.
    raw = " ".join(w.text for w in words)
    punct = min(1.0, (raw.count("?") * 0.3 + raw.count("!") * 0.2
                      + len(re.findall(r"\d+", raw)) * 0.15))

    # 4. Audio energy: loud + dynamic beats flat.
    mean_e, peak_e = _energy_stats(energy, hop, start, end)
    energy_score = min(1.0, mean_e * 0.6 + peak_e * 0.4)
    if peak_e > 0.8:
        reasons.append("audio energy peak")

    # 5. Pacing: ~2.2-3.2 words/sec is the sweet spot for shorts.
    wps = len(words) / dur
    pacing = max(0.0, 1.0 - abs(wps - 2.7) / 2.0)

    # 6. Visual change density (scene cuts per 10s, capped).
    cuts = sum(1 for s in scenes if start <= s < end)
    visual = min(1.0, cuts / max(1.0, dur / 10.0) * 0.5)

    # 7. Completeness: ends on sentence punctuation.
    complete = 1.0 if _SENT_END.search(words[-1].text) else 0.4

    total = (hook * 0.30 + density * 0.15 + punct * 0.10
             + energy_score * 0.20 + pacing * 0.10
             + visual * 0.05 + complete * 0.10)
    return round(total * 100, 1), reasons


def make_hook(words: list[Word], max_words: int = 7) -> str:
    """Short punchy hook line from the opening words (at least 3 words
    when the transcript has them — a one-word hook never stops a scroll)."""
    picked = []
    for w in words:
        picked.append(w.text.strip())
        if len(picked) >= max_words:
            break
        if _SENT_END.search(w.text) and len(picked) >= 3:
            break
    hook = " ".join(picked).strip(" .")
    return hook[:60].upper()


# Function/hook words an LLM hook may use even if the transcript does not
# contain them verbatim ("NOBODY EXPECTED THIS" is fine; "DIABAND" is not).
_HOOK_ALLOWED = HOOK_WORDS | EMOTION_WORDS | {
    "the", "a", "an", "this", "that", "it", "its", "is", "are", "was",
    "were", "you", "your", "i", "we", "he", "she", "they", "them", "my",
    "me", "him", "her", "us", "and", "or", "but", "so", "then", "than",
    "to", "of", "in", "on", "at", "for", "with", "without", "from",
    "into", "over", "under", "again", "still", "just", "even", "really",
    "very", "so", "too", "not", "no", "yes", "do", "does", "did", "can",
    "could", "will", "would", "should", "if", "when", "what", "why",
    "how", "who", "where", "expected", "happened", "happens", "watch",
    "see", "gets", "got", "goes", "went", "comes", "came", "turns",
    "turned", "left", "gone", "back", "away", "out", "up", "down",
    "off", "all", "one", "two", "first", "last", "next", "before",
    "after", "until", "while", "about", "like", "more", "most",
    "yeh", "woh", "hai", "hain", "tha", "thi", "aur", "bhi", "nahi",
    "mat", "kar", "karo", "hua", "hoga", "gaya", "aaya", "dekho",
    "ye", "wo", "is", "us", "ne", "ko", "se", "me", "mein", "par",
    # Common English hook vocabulary (creative hooks need not quote the
    # transcript, but invented non-words like "DIABAND" still fail).
    "big", "small", "huge", "massive", "tiny", "revealed", "reveal",
    "surprise", "surprised", "shocked", "shocking", "amazing", "insane",
    "crazy", "wild", "epic", "legendary", "rare", "hidden", "secret",
    "mystery", "strange", "weird", "creepy", "scary", "dangerous",
    "deadly", "broken", "destroyed", "abandoned", "lost", "found",
    "missing", "stolen", "caught", "exposed", "banned", "illegal",
    "free", "rich", "poor", "money", "million", "billion", "crore",
    "lakh", "players", "left", "alive", "dead", "death", "killed",
    "survived", "won", "win", "lose", "fails", "failed",
    "works", "worked", "changed", "everything", "nothing", "something",
    "anything", "someone", "anyone", "everyone", "nobody", "people",
    "man", "woman", "girl", "boy", "king", "queen", "world", "india",
    "indian", "years", "year", "days", "day", "night", "hours",
    "minutes", "seconds", "time", "life", "story", "truth", "lie",
    "lies", "real", "fake", "true", "false", "test", "hook", "part",
    "episode", "final", "ending", "beginning", "start", "end",
    "against", "versus", "challenge", "impossible", "possible",
    "believe", "believed", "think", "thought", "know", "knew",
    "told", "said", "says", "asked", "answer", "question",
    "reason", "because", "inside", "outside", "behind", "under",
    "above", "below", "between", "through", "across", "around",
    "house", "home", "room", "door", "city", "village", "game",
    "server", "diamond", "gold", "treasure", "boss", "fight",
    "battle", "war", "attack", "escape", "trapped", "alone",
    "together", "friend", "friends", "family", "mother", "father",
    "brother", "sister", "love", "heart", "happy", "sad",
    "angry", "funny", "comedy", "horror", "ghost", "magic", "power",
    "strong", "weak", "fast", "slow", "hard", "easy", "simple",
    "best", "worst", "greatest", "biggest", "smallest", "fastest",
    "oldest", "youngest", "richest", "poorest", "danger", "risk",
    "safe", "safety", "warning", "alert", "breaking", "viral",
    "trending", "famous", "unknown", "untold", "forgotten",
}


def _hook_tokens(hook: str) -> list[str]:
    return [t for t in (clean_word(w) for w in hook.split()) if t]


def _rebuild_hook(words: list[Word], min_words: int = 3,
                  max_words: int = 7) -> str:
    """Hook from the clip's strongest transcript phrase (ALL CAPS)."""
    if not words:
        return "WATCH THIS"
    sentences = split_sentences(words) or [words]
    best, best_rank = sentences[0], -1.0
    for sent in sentences:
        toks = [clean_word(w.text) for w in sent]
        raw = " ".join(w.text for w in sent)
        rank = (sum(1 for t in toks if t in HOOK_WORDS) * 2.0
                + sum(1 for t in toks if t in EMOTION_WORDS)
                + (1.5 if "?" in raw else 0.0)
                + (1.0 if "!" in raw else 0.0)
                + (1.0 if any(ch.isdigit() for ch in raw) else 0.0))
        if rank > best_rank:
            best, best_rank = sent, rank
    picked = [w.text.strip() for w in best]
    # Too short ("WHAT")? Keep eating following words until min_words.
    if len(picked) < min_words:
        idx = words.index(best[-1]) + 1 if best else 0
        while len(picked) < min_words and idx < len(words):
            picked.append(words[idx].text.strip())
            idx += 1
    # Skip leading fillers when we have words to spare.
    while len(picked) > min_words and clean_word(picked[0]) in FILLER_WORDS:
        picked.pop(0)
    hook = " ".join(picked[:max_words]).strip(" .!?।,;:")
    return hook[:60].upper() or "WATCH THIS"


def sanitize_hook(hook: str, words: list[Word]) -> str:
    """Validate an LLM/brain hook against the clip transcript.

    A hook is kept when it has 3-7 words and every word is either in the
    transcript, a known hook/function word, or a number. One stray
    invented word is dropped if 3+ good words remain; anything else
    (single word, gibberish like "SURPRISE DIABAND") is rebuilt from the
    strongest transcript phrase."""
    from . import rustcore

    rust = rustcore.run({"op": "sanitize_hook", "hook": hook or "",
                         "words": [w.__dict__ for w in words]})
    if rust is not None and rust.get("hook"):
        return rust["hook"]
    hook = (hook or "").strip().upper()
    toks = _hook_tokens(hook)
    if not toks or not words:
        return _rebuild_hook(words) if words else (hook or "WATCH THIS")
    vocab = {clean_word(w.text) for w in words}
    good = [t for t in toks
            if t in vocab or t in _HOOK_ALLOWED or t.isdigit()]
    if len(good) == len(toks) and 2 <= len(toks) <= 7:
        return hook[:60]
    if len(good) >= 3 and len(toks) - len(good) <= 1 and len(good) <= 7:
        return " ".join(good).upper()[:60]
    return _rebuild_hook(words)


def find_highlights(words: list[Word], energy: list[float] | None = None,
                    hop: float = 0.5, scenes: list[float] | None = None,
                    top_n: int = 5, min_dur: float = 15.0,
                    max_dur: float = 60.0) -> list[Clip]:
    """Ranked non-overlapping clips via the scoring brain (brain.py).

    Transcript sentences become brain segments; the energy curve is
    resampled to one value per second. `scenes` is accepted for API
    compatibility (the brain scores transcript + energy)."""
    from . import brain, rustcore

    if not words:
        return []
    segments = [{"start": s[0].start, "end": s[-1].end,
                 "text": " ".join(w.text for w in s)}
                for s in split_sentences(words)]
    picked = None
    rust = rustcore.run({
        "op": "score", "segments": segments, "energy": energy or None,
        "hop": hop, "top_n": top_n, "min_dur": min_dur,
        "max_dur": max_dur})
    if rust is not None:
        picked = [{"start": c["start"], "end": c["end"],
                   "score": c["score"], "headline": c["headline"],
                   "reasons": c["reasons"]} for c in rust["clips"]]
    if picked is None:
        per_second: list[float] = []
        if energy:
            total = int(words[-1].end) + 1
            for sec in range(total):
                i0 = int(sec / hop)
                i1 = max(i0 + 1, int((sec + 1) / hop))
                chunk = energy[i0:i1]
                per_second.append(max(chunk) if chunk else 0.0)
        picked = brain.extract_viral_clips(
            segments, per_second or None, top_n=top_n,
            min_dur=min_dur, max_dur=max_dur)
    clips = []
    for p in picked:
        win = [w for w in words if p["start"] <= w.start < p["end"]]
        clips.append(Clip(start=p["start"], end=p["end"], score=p["score"],
                          hook=p["headline"], words=win,
                          reasons=p["reasons"]))
    return clips
