"""Smart camera-angle switching: FACE angle <-> SCENE angle.

The unique clipmind framing: the camera moves by itself. While the
narrator speaks with energy, the clip shows his face (tight full-bleed
portrait crop, face-tracked). For gameplay/action moments and pauses it
pulls back to the SCENE angle (wide fit, solid bars). It switches back
and forth every few seconds — adal-badal — at natural boundaries
(sentence ends / speech gaps), never mid-word.

Decisions are signal-based and honest: speech activity from transcript
word timings, emphasis from audio energy, face presence from the
multi-scale YuNet face track (short facecam misses filled, long
absences kept absent). No face found anywhere -> the whole clip stays
SCENE angle, and any planned FACE segment containing no actual face
sample is converted to SCENE (there is no face to cut to, and we
don't fake one — no gameplay crop at a remembered position).
"""
from __future__ import annotations

from dataclasses import dataclass

FACE = "face"
SCENE = "scene"

# pace -> (min segment seconds, max segment seconds)
PACES = {
    "calm": (5.0, 9.0),
    "normal": (3.5, 7.0),
    "fast": (2.5, 5.0),
}

_BIN = 0.5  # decision resolution, seconds


@dataclass
class AngleSegment:
    start: float   # clip-relative seconds
    end: float
    angle: str     # FACE | SCENE

    @property
    def duration(self) -> float:
        return self.end - self.start


def _speech_bins(words, duration: float) -> list[float]:
    """Fraction of each 0.5s bin covered by spoken words (clip-relative
    word times expected: word.start/word.end already relative)."""
    n = max(1, int(duration / _BIN) + 1)
    cover = [0.0] * n
    for w in words:
        i0 = max(0, int(w.start / _BIN))
        i1 = min(n - 1, int(max(w.start, w.end - 1e-6) / _BIN))
        for i in range(i0, i1 + 1):
            lo, hi = i * _BIN, (i + 1) * _BIN
            cover[i] += max(0.0, min(w.end, hi) - max(w.start, lo)) / _BIN
    return [min(1.0, c) for c in cover]


def _face_bins(face_track, duration: float) -> list[bool]:
    """Per-bin face presence from [(t, x, y, found)] samples."""
    n = max(1, int(duration / _BIN) + 1)
    present = [False] * n
    for sample in face_track or []:
        t, found = sample[0], sample[3]
        if found:
            i = min(n - 1, max(0, int(t / _BIN)))
            present[i] = True
    # A face seen within one bin (0.5s) counts; wider dilation used
    # to leak FACE desire into stretches where the facecam had
    # genuinely left the screen.
    return [any(present[j] for j in range(max(0, i - 1),
                                          min(n, i + 2)))
            for i in range(n)]


def desired_angles(words, energy, face_track, duration: float) -> list[str]:
    """Per-0.5s-bin desired angle.

    FACE when a face is present AND the narrator is speaking with some
    energy; SCENE for pauses, quiet/action stretches, or no face.
    `energy` is per-0.5s RMS 0-1 (clip-relative) or None.
    """
    speech = _speech_bins(words, duration)
    face = _face_bins(face_track, duration)
    n = len(speech)
    if energy:
        e = [energy[min(i, len(energy) - 1)] for i in range(n)]
        ordered = sorted(e)
        # Emphasis = energy above the clip's own lower-middle range.
        thresh = ordered[int(0.4 * (len(ordered) - 1))] if ordered else 0.0
    else:
        e = [0.5] * n
        thresh = 0.0
    out = []
    for i in range(n):
        speaking = speech[i] >= 0.35
        emphatic = e[i] >= thresh
        out.append(FACE if (face[i] and speaking and emphatic) else SCENE)
    return out


def _boundaries(words, duration: float) -> list[float]:
    """Natural switch points: sentence ends and speech gaps > 0.3s.
    Never mid-word — every point is a word end."""
    pts = []
    ws = sorted(words, key=lambda w: w.start)
    for i, w in enumerate(ws):
        text = w.text.strip()
        gap = (ws[i + 1].start - w.end) if i + 1 < len(ws) else 0.0
        if text.endswith((".", "!", "?", "।")) or gap > 0.3:
            if 0.0 < w.end < duration:
                pts.append(round(w.end, 3))
    return pts


def _snap(t: float, bounds: list[float], lo: float, hi: float) -> float:
    """Snap switch time t to nearest natural boundary within [lo, hi];
    fall back to t clamped into range."""
    cands = [b for b in bounds if lo <= b <= hi]
    if cands:
        return min(cands, key=lambda b: abs(b - t))
    return min(max(t, lo), hi)


def plan_angles(words, energy, face_track, duration: float,
                pace: str = "normal") -> list[AngleSegment]:
    """Alternating FACE/SCENE segments covering [0, duration].

    words: clip-relative Word-like objects. energy: per-0.5s 0-1 or
    None. face_track: [(t, x, y, found)] clip-relative.
    """
    if pace not in PACES:
        raise ValueError(f"unknown --angle-pace {pace!r}; "
                         f"choose from: {', '.join(PACES)}")
    min_dur, max_dur = PACES[pace]
    if duration <= min_dur:
        # Too short to switch: one angle, face if he's talking to camera.
        want = desired_angles(words, energy, face_track, duration)
        angle = FACE if want.count(FACE) > len(want) / 2 else SCENE
        return _validate([AngleSegment(0.0, duration, angle)], face_track)

    want = desired_angles(words, energy, face_track, duration)
    face_anywhere = any(s[3] for s in (face_track or []))
    if not face_anywhere:
        return [AngleSegment(0.0, duration, SCENE)]

    bounds = _boundaries(words, duration)

    def majority(t0: float, t1: float) -> str:
        i0 = max(0, int(t0 / _BIN))
        i1 = min(len(want), max(i0 + 1, int(t1 / _BIN)))
        seg = want[i0:i1]
        return FACE if seg.count(FACE) * 2 >= len(seg) else SCENE

    # Opening angle: face if he's speaking to camera at the hook,
    # else scene. (Hook moment reads best on the face.)
    current = majority(0.0, min(duration, 3.0))
    segments: list[AngleSegment] = []
    start = 0.0
    while duration - start > min_dur:
        # Ideal switch: when the desired angle flips for good, but no
        # earlier than min_dur and no later than max_dur.
        ideal = start + max_dur
        t = start + min_dur
        while t <= min(start + max_dur, duration - min_dur):
            if majority(t, min(duration, t + 1.5)) != current:
                ideal = t
                break
            t += _BIN
        lo = start + min_dur
        hi = min(start + max_dur, duration - min_dur)
        if hi <= lo:
            break
        switch = _snap(ideal, bounds, lo, hi)
        segments.append(AngleSegment(start, switch, current))
        start = switch
        # Alternate: prefer the other angle (adal-badal), unless the
        # signals overwhelmingly demand staying (e.g. long pause with
        # no face -> don't cut to an empty face angle).
        other = SCENE if current == FACE else FACE
        ahead = want[int(start / _BIN):int(min(duration, start + 3.5) / _BIN)]
        face_soon = any(f and start - 2.0 <= t <= start + max_dur
                        for t, _x, _y, f in (face_track or []))
        if other == FACE and not face_soon:
            current = SCENE  # no face to cut to in this stretch
        elif other == SCENE and ahead and ahead.count(SCENE) == 0 \
                and duration - start > max_dur:
            current = FACE  # pure talking stretch: stay, switch later
        else:
            current = other
    segments.append(AngleSegment(start, duration, current))

    return _validate(segments, face_track)


def _validate(segments: list[AngleSegment], face_track
              ) -> list[AngleSegment]:
    """Honest fallback: FACE time with no actual face becomes SCENE.

    Alternation never overrides reality — showing gameplay at a
    remembered face position is a fake angle. Each found sample
    covers +-0.75s; uncovered stretches inside a FACE segment are
    cut back to SCENE, and face pieces shorter than 2s are dropped
    to SCENE too (a 1-second face flash reads as a glitch)."""
    found = sorted(s[0] for s in (face_track or []) if s[3])
    pieces: list[AngleSegment] = []
    for seg in segments:
        if seg.angle != FACE:
            pieces.append(seg)
            continue
        cover = []
        for t in found:
            lo, hi = max(seg.start, t - 0.75), min(seg.end, t + 0.75)
            if hi > lo:
                if cover and lo <= cover[-1][1]:
                    cover[-1] = (cover[-1][0], max(cover[-1][1], hi))
                else:
                    cover.append((lo, hi))
        cover = [(a, b) for a, b in cover if b - a >= 2.0]
        if not cover:
            pieces.append(AngleSegment(seg.start, seg.end, SCENE))
            continue
        cursor = seg.start
        for a, b in cover:
            if a > cursor:
                pieces.append(AngleSegment(cursor, a, SCENE))
            pieces.append(AngleSegment(a, b, FACE))
            cursor = b
        if cursor < seg.end:
            pieces.append(AngleSegment(cursor, seg.end, SCENE))
    out: list[AngleSegment] = []
    for seg in pieces:
        if out and out[-1].angle == seg.angle:
            out[-1] = AngleSegment(out[-1].start, seg.end, seg.angle)
        else:
            out.append(seg)
    return out


def angle_at(segments: list[AngleSegment], t: float) -> str:
    for seg in segments:
        if seg.start <= t < seg.end:
            return seg.angle
    return segments[-1].angle if segments else SCENE
