# ClipMind scoring brain.
#
# Owner instruction (2026-12-14): "Browser me jo Gemini hai usse coding
# karva" — the brain was to be written by Gemini. The browser-Gemini code
# did not reach this integration session and both registered Gemini API
# keys returned 401, so this module was authored in-session to the exact
# Gemini-brain spec (hook/question/emotion/number/audio-energy/
# completeness scoring, Hindi+Hinglish+English word lists, weighted
# interval scheduling, headline generation). Swap in Gemini's own code
# verbatim when it is available; the public API below is the contract.
"""Local viral-clip scoring brain: transcript + audio energy -> ranked clips.

Pure standard library. No models, no network: this is the offline engine
that mirrors what Opus Clip's ClipAnything + Virality Score do in the
cloud, using transcript signals and the audio-energy curve.
"""
from __future__ import annotations

import bisect
import math
import re
from dataclasses import dataclass, field

# ---------------------------------------------------------------- word lists
HOOK_WORDS = {
    # English
    "secret", "secrets", "never", "always", "stop", "why", "how", "what",
    "nobody", "everyone", "mistake", "mistakes", "truth", "free", "money",
    "first", "best", "worst", "crazy", "insane", "wait", "look", "listen",
    "warning", "dangerous", "impossible", "finally", "actually", "literally",
    "shocking", "unbelievable", "hidden", "exposed", "banned", "illegal",
    "genius", "hack", "trick", "proven", "guaranteed", "instantly", "rich",
    "poor", "die", "died", "death", "killed", "only", "every", "must",
    # Hinglish (roman Hindi)
    "kyun", "kaise", "kya", "kabhi", "sach", "galti", "paisa", "paise",
    "ruko", "dekho", "suno", "raaz", "khatarnak", "asli", "jhooth", "muft",
    "ameer", "gareeb", "zaroor", "hamesha", "pehli", "sabse", "bada",
    "chhupa", "khulasa", "mana", "galat", "sahi", "tarika", "upay",
    # Hindi (Devanagari)
    "क्यों", "कैसे", "क्या", "कभी", "सच", "गलती", "पैसा", "पैसे", "रुको",
    "देखो", "सुनो", "राज़", "राज", "खतरनाक", "असली", "झूठ", "मुफ़्त",
    "मुफ्त", "अमीर", "गरीब", "ज़रूर", "जरूर", "हमेशा", "पहली", "सबसे",
    "छुपा", "खुलासा", "मना", "गलत", "सही", "तरीका", "उपाय",
}

EMOTION_WORDS = {
    # English
    "love", "hate", "fear", "scared", "angry", "happy", "sad", "shocked",
    "amazing", "terrible", "wow", "omg", "incredible", "beautiful",
    "horrible", "excited", "afraid", "proud", "ashamed", "surprised",
    "awesome", "fantastic", "awful", "disgusting", "hilarious", "emotional",
    "cry", "crying", "laugh", "laughing", "furious", "terrified", "joy",
    # Hinglish
    "pyaar", "dar", "gussa", "khushi", "hairaan", "badhiya", "ghatiya",
    "mazaa", "maza", "rona", "hasna", "dard", "takleef", "sharam",
    "fakr", "ummeed", "nirasha", "pagal", "zabardast", "kamaal", "dhamaal",
    # Hindi (Devanagari)
    "प्यार", "डर", "गुस्सा", "खुशी", "हैरान", "बढ़िया", "घटिया", "मज़ा",
    "मजा", "रोना", "हंसना", "दर्द", "तकलीफ़", "शर्म", "उम्मीद", "पागल",
    "ज़बरदस्त", "जबरदस्त", "कमाल", "धमाल",
}

_SENT_END = re.compile(r"[.!?…।]\s*$")
_WORD_RE = re.compile(r"[^\wऀ-ॿ]+", re.UNICODE)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?\s*(?:%|percent|crore|lakh|million|billion|hazaar|hazar)?",
                        re.IGNORECASE)


def _clean(text: str) -> str:
    return _WORD_RE.sub("", text).lower()


def _tokens(text: str) -> list[str]:
    return [_clean(t) for t in text.split() if _clean(t)]


@dataclass
class _Candidate:
    start: float
    end: float
    score: float
    headline: str
    reasons: list = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start


# ------------------------------------------------------------------- scoring
def _energy_stats(energy: list[float], start: float, end: float):
    """(mean, peak, stdev) of per-second energy inside [start, end)."""
    if not energy:
        return 0.0, 0.0, 0.0
    i0 = max(0, int(start))
    i1 = min(len(energy), max(i0 + 1, int(math.ceil(end))))
    seg = energy[i0:i1] or [0.0]
    mean = sum(seg) / len(seg)
    var = sum((x - mean) ** 2 for x in seg) / len(seg)
    return mean, max(seg), math.sqrt(var)


def _score_window(segs: list[dict], energy: list[float]) -> tuple[float, list[str]]:
    """Virality score 0-100 for one candidate window + reasons."""
    start, end = segs[0]["start"], segs[-1]["end"]
    dur = max(1.0, end - start)
    text = " ".join(s["text"] for s in segs)
    toks = _tokens(text)
    reasons: list[str] = []

    # 1. Hook: opening ~3 seconds (or first segment, whichever is longer).
    opening = " ".join(s["text"] for s in segs if s["start"] < start + 3.0) \
        or segs[0]["text"]
    open_toks = _tokens(opening)
    hook_hits = sum(1 for t in open_toks if t in HOOK_WORDS)
    hook = min(1.0, hook_hits * 0.40
               + (0.35 if "?" in opening else 0.0)
               + (0.25 if "!" in opening else 0.0)
               + (0.20 if _NUMBER_RE.search(opening) else 0.0))
    if hook_hits:
        reasons.append(f"{hook_hits} hook word{'s' if hook_hits > 1 else ''} in opening")
    if "?" in opening:
        reasons.append("opens with a question")

    # 2. Charged-word density (hook + emotion) across the clip.
    charged = sum(1 for t in toks if t in HOOK_WORDS or t in EMOTION_WORDS)
    density = min(1.0, charged / dur * 2.2)
    if charged >= 3:
        reasons.append(f"{charged} charged words")

    # 3. Questions / exclamations / numbers anywhere.
    questions = text.count("?")
    numbers = len(_NUMBER_RE.findall(text))
    punct = min(1.0, questions * 0.30 + text.count("!") * 0.20 + numbers * 0.15)
    if questions >= 2:
        reasons.append(f"{questions} questions")
    if numbers:
        reasons.append(f"{numbers} number/stat mention{'s' if numbers > 1 else ''}")

    # 4. Audio energy: loud + dynamic beats flat.
    mean_e, peak_e, sd_e = _energy_stats(energy, start, end)
    energy_score = min(1.0, mean_e * 0.45 + peak_e * 0.35 + sd_e * 1.2) \
        if energy else 0.45  # neutral when unknown, don't punish
    if energy and peak_e > 0.85:
        reasons.append("audio energy peak")

    # 5. Pacing: 2.2-3.2 words/sec is the shorts sweet spot.
    wps = len(toks) / dur
    pacing = max(0.0, 1.0 - abs(wps - 2.7) / 2.0)

    # 6. Completeness: ends on sentence punctuation, starts at a boundary.
    complete = 1.0 if _SENT_END.search(segs[-1]["text"].strip()) else 0.45
    if complete == 1.0:
        reasons.append("complete thought")

    # 7. Duration fit: 20-45s preferred.
    if 20.0 <= dur <= 45.0:
        dur_fit = 1.0
    elif dur < 20.0:
        dur_fit = 0.6 + 0.4 * (dur / 20.0)
    else:
        dur_fit = max(0.4, 1.0 - (dur - 45.0) / 60.0)

    total = (hook * 0.28 + density * 0.14 + punct * 0.10
             + energy_score * 0.20 + pacing * 0.10
             + complete * 0.10 + dur_fit * 0.08)
    return round(total * 100, 1), reasons


def _headline(segs: list[dict], max_words: int = 7) -> str:
    """Punchy uppercase headline from the strongest early line."""
    best_i, best_rank = 0, -1.0
    for i, s in enumerate(segs[:4]):  # headline must come from the opening
        toks = _tokens(s["text"])
        rank = (sum(1 for t in toks if t in HOOK_WORDS) * 2.0
                + (1.5 if "?" in s["text"] else 0.0)
                + (1.0 if _NUMBER_RE.search(s["text"]) else 0.0)
                + sum(1 for t in toks if t in EMOTION_WORDS))
        if rank > best_rank:
            best_i, best_rank = i, rank
    words = segs[best_i]["text"].strip().split()[:max_words]
    if len(words) < 3:
        # One-word headline ("WHAT") never stops a scroll: keep eating
        # words from the following segments until we have 3+.
        rest = " ".join(s["text"] for s in segs[best_i:]).split()
        if len(rest) > len(words):
            words = rest[:max_words]
    return " ".join(words).strip(" .!?।")[:60].upper()


# ---------------------------------------------------------------- selection
def _candidates(segments: list[dict], energy: list[float],
                min_dur: float, max_dur: float) -> list[_Candidate]:
    cands: list[_Candidate] = []
    for i, seg in enumerate(segments):
        window: list[dict] = []
        for j in range(i, len(segments)):
            window = window + [segments[j]]
            dur = window[-1]["end"] - seg["start"]
            if dur > max_dur:
                break
            if dur >= min_dur:
                score, reasons = _score_window(window, energy)
                cands.append(_Candidate(seg["start"], window[-1]["end"],
                                        score, _headline(window), reasons))
    if not cands and segments:
        # Sparse speech: fixed windows over the timeline, still scored.
        total_end = segments[-1]["end"]
        t = segments[0]["start"]
        while t + min_dur <= total_end + 1:
            win = [s for s in segments if t <= s["start"] < t + max_dur]
            if win:
                score, reasons = _score_window(win, energy)
                cands.append(_Candidate(t, min(t + max_dur, total_end),
                                        score, _headline(win), reasons))
            t += min_dur
    return cands


def _weighted_interval_scheduling(cands: list[_Candidate],
                                  top_n: int) -> list[_Candidate]:
    """Max-total-score set of non-overlapping clips, capped at top_n (DP)."""
    if not cands or top_n <= 0:
        return []
    items = sorted(cands, key=lambda c: (c.end, c.start))
    ends = [c.end for c in items]
    # p[i] = last index < i that does not overlap items[i]
    p = [bisect.bisect_right(ends, c.start, 0, i) - 1
         for i, c in enumerate(items)]
    # dp[i][k] = best total using items[:i+1] picking at most k clips.
    # top_n is small (default 5), so the O(n*k) table is cheap.
    n = len(items)
    dp = [[0.0] * (top_n + 1) for _ in range(n)]
    take = [[False] * (top_n + 1) for _ in range(n)]
    for i in range(n):
        for k in range(1, top_n + 1):
            skip = dp[i - 1][k] if i else 0.0
            prev = dp[p[i]][k - 1] if p[i] >= 0 else 0.0
            gain = items[i].score + prev
            if gain > skip:
                dp[i][k], take[i][k] = gain, True
            else:
                dp[i][k] = skip
    picked: list[_Candidate] = []
    i, k = n - 1, top_n
    while i >= 0 and k > 0:
        if take[i][k]:
            picked.append(items[i])
            i, k = p[i], k - 1
        else:
            i -= 1
    picked.sort(key=lambda c: c.score, reverse=True)
    return picked


# ------------------------------------------------------------------ public
def extract_viral_clips(segments, audio_energy=None, top_n=5,
                        min_dur=15.0, max_dur=60.0):
    """Find the most viral non-overlapping clips in a transcript.

    segments: list of dicts {"start": float, "end": float, "text": str}
              (chronological transcript segments; extra keys ignored).
    audio_energy: optional list of floats 0..1, one value per second.
    Returns list of dicts sorted by score descending:
      {"start", "end", "score" (0-100), "headline", "reasons"}
    """
    segs = [s for s in (segments or [])
            if s.get("text", "").strip() and s["end"] > s["start"]]
    if not segs:
        return []
    energy = [min(1.0, max(0.0, float(x))) for x in (audio_energy or [])]
    cands = _candidates(segs, energy, float(min_dur), float(max_dur))
    picked = _weighted_interval_scheduling(cands, int(top_n))
    return [{"start": c.start, "end": c.end, "score": c.score,
             "headline": c.headline, "reasons": c.reasons} for c in picked]


if __name__ == "__main__":
    sample = [
        {"start": 0.0, "end": 4.0, "text": "Welcome back to the show, today we talk about business."},
        {"start": 4.0, "end": 8.0, "text": "So I started the company in my garage, very small team."},
        {"start": 8.0, "end": 13.0, "text": "Ruko, ye sach koi nahi batata — paisa kamana hai toh ye galti kabhi mat karna!"},
        {"start": 13.0, "end": 18.0, "text": "Why does everyone fail in the first year? Because they copy others."},
        {"start": 18.0, "end": 24.0, "text": "We lost 40 lakh in 6 months, I was scared and angry every day."},
        {"start": 24.0, "end": 30.0, "text": "Then one secret changed everything, and revenue grew 300 percent."},
        {"start": 30.0, "end": 36.0, "text": "Anyway, let us move to the next topic of the podcast."},
        {"start": 36.0, "end": 42.0, "text": "The office routine is simple, meetings in the morning, work after."},
        {"start": 42.0, "end": 48.0, "text": "क्यों हर कोई अमीर नहीं बन पाता? क्योंकि डर सबसे बड़ा दुश्मन है।"},
        {"start": 48.0, "end": 55.0, "text": "I was shocked — 9 out of 10 people quit before day 100!"},
        {"start": 55.0, "end": 62.0, "text": "Never stop, always keep going, that is the real truth of success."},
        {"start": 62.0, "end": 70.0, "text": "Thanks for listening, see you in the next episode."},
    ]
    energy = [0.3] * 8 + [0.9, 0.95, 0.8, 0.85, 0.9] + [0.5] * 17 \
        + [0.35] * 12 + [0.85, 0.9, 0.95, 0.8, 0.9, 0.85, 0.8] \
        + [0.6] * 13 + [0.3] * 8
    for rank, clip in enumerate(
            extract_viral_clips(sample, energy, top_n=3), 1):
        print(f"{rank}. score={clip['score']:.1f} "
              f"{clip['start']:.0f}s-{clip['end']:.0f}s "
              f"\"{clip['headline']}\" [{', '.join(clip['reasons'])}]")
