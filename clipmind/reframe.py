"""AI reframe: follow the speaker's face when cropping 16:9 -> 9:16.

Faces are sampled at 2 fps with multi-scale OpenCV YuNet (Haar only
as fallback), frames decoded via ffmpeg so AV1/VP9 sources work, the
crop centre is
smoothed, and the result is a piecewise-linear ffmpeg crop-x expression so
the whole clip renders in one encode pass. No face -> centre crop.

Zoom: 1.0 is the classic full-height 9:16 crop (only ~32% of a 16:9
frame's width — very tight, background invisible). The default 0.55
widens the crop window to ~58% of the source width so the scene stays
visible; the wider-than-9:16 crop is placed over a blurred background
with the face in the upper third. --zoom 0.8 is mildly wider than
classic, 1.2 is tighter than classic.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

_CASCADE = os.path.join(os.path.dirname(__file__), "assets",
                        "haarcascade_frontalface_default.xml")

DEFAULT_ZOOM = 0.55


def fit_layout(src_w: int, src_h: int, out_w: int, out_h: int
               ) -> tuple[int, int, int, int]:
    """(fg_w, fg_h, pad_x, pad_y): ENTIRE source frame fitted inside the
    output canvas — zero crop, zero zoom, aspect preserved exactly.
    1920x1080 into 1080x1920 -> 1080x608 centred, solid bars top/bottom."""
    scale = min(out_w / src_w, out_h / src_h)
    fg_w = max(2, int(round(src_w * scale)) // 2 * 2)
    fg_h = max(2, int(round(src_h * scale)) // 2 * 2)
    fg_w, fg_h = min(fg_w, out_w), min(fg_h, out_h)
    return fg_w, fg_h, (out_w - fg_w) // 2, (out_h - fg_h) // 2


DEFAULT_FILL = 0.58


def fill_layout(src_w: int, src_h: int, out_w: int, out_h: int,
                fill: float = DEFAULT_FILL
                ) -> tuple[int, int, int, int, int, int]:
    """(fg_w, fg_h, pad_x, pad_y, crop_w, crop_h) for fit framing.

    The video is scaled so its height is ``fill`` of the canvas height
    (default 0.58: 1920x1080 -> 1114px tall in 1080x1920, bars shrink
    from 656px to ~403px top/bottom), then a symmetric centre crop
    takes whatever width overflows. Solid bars, NO blur, hook in the
    top bar, captions in the bottom bar.

    Honest tradeoff: smaller bars = more side crop. For 16:9 at the
    default fill 0.58 only ~55% of the source width survives (~45%
    cropped, split both sides); fill=0.32 keeps the whole frame
    (608px tall, 656px bars); fill=1.0 is full-bleed portrait crop
    (~32% of width, no bars). There is no geometry with small bars
    AND the whole wide frame — pick your point on the line."""
    if not 0.3 <= fill <= 1.0:
        raise ValueError(f"--fill must be 0.3-1.0, got {fill}")
    fg_h = max(2, int(round(out_h * fill)) // 2 * 2)
    fg_h = min(fg_h, out_h)
    scale = fg_h / src_h
    if src_w * scale <= out_w:
        # Whole frame fits width-wise: no crop at all.
        crop_w = src_w
        fg_w = max(2, int(round(src_w * scale)) // 2 * 2)
    else:
        crop_w = max(2, int(round(out_w / scale)) // 2 * 2)
        if crop_w >= src_w - 4:
            # Within a few px of whole-frame: snap, no crop.
            crop_w = src_w
        fg_w = out_w
    fg_w = min(out_w, fg_w)
    return (fg_w, fg_h, (out_w - fg_w) // 2, (out_h - fg_h) // 2,
            crop_w, src_h)


@dataclass
class FaceSample:
    """One sampled instant of face presence.

    found: a usable face is here (detected, or short-gap facecam fill).
    detected: the detector itself saw a face in this frame.
    box: (x, y, w, h) as frame fractions, or None.
    source: 'yunet' | 'haar' | 'facecam' | 'none'."""
    t: float
    x: float
    y: float
    found: bool
    box: tuple | None = None
    score: float = 0.0
    source: str = "none"
    detected: bool = False


_YUNET = os.path.join(os.path.dirname(__file__), "assets", "models",
                      "face_detection_yunet_2023mar.onnx")
# Multi-scale YuNet: a face counts when two scales agree on where it
# is, or one scale is very confident. Tuned on real facecam footage:
# single-scale low thresholds invent faces in gameplay textures;
# agreement across scales killed every false positive while keeping
# small/profile facecams Haar missed entirely.
_YUNET_SCALES = (640, 960, 1280)
_YUNET_SCORE = 0.4
_YUNET_SOLO_SCORE = 0.75
_MIN_FACE_W = 0.045  # of frame width; smaller = texture noise


_YUNET_CACHE: dict = {}


def _yunet_detector(w: int, h: int):
    """Cached FaceDetectorYN per input size (creation is pricey)."""
    import cv2
    if (w, h) not in _YUNET_CACHE:
        try:
            _YUNET_CACHE[(w, h)] = cv2.FaceDetectorYN.create(
                _YUNET, "", (w, h), _YUNET_SCORE, 0.3, 5000)
        except Exception:  # noqa: BLE001
            _YUNET_CACHE[(w, h)] = None
    return _YUNET_CACHE[(w, h)]


def _yunet_faces(frame) -> list[tuple] | None:
    """[(x, y, w, h, score)] frame fractions via multi-scale YuNet,
    or None when YuNet is unavailable (caller falls back to Haar)."""
    try:
        import cv2
        if not hasattr(cv2, "FaceDetectorYN") or not os.path.exists(_YUNET):
            return None
    except Exception:  # noqa: BLE001
        return None
    src_h, src_w = frame.shape[:2]
    cands = []
    # Middle scale first: a very confident face there needs no
    # corroboration; anything weaker must agree across scales.
    scales = [w for w in (960, 640, 1280) if w <= src_w * 2]
    for idx, w in enumerate(scales):
        h = max(2, int(round(w * src_h / src_w)))
        det = _yunet_detector(w, h)
        if det is None:
            return None
        img = cv2.resize(frame, (w, h)) if w != src_w else frame
        try:
            _n, faces = det.detect(img)
        except Exception:  # noqa: BLE001
            return None
        for r in (faces if faces is not None else []):
            if r[2] / w >= _MIN_FACE_W:
                cands.append((float(r[0]) / w, float(r[1]) / h,
                              float(r[2]) / w, float(r[3]) / h,
                              float(r[-1])))
        if idx == 0 and any(c[4] >= _YUNET_SOLO_SCORE for c in cands):
            break
    # Cluster candidates from different scales by centre proximity.
    clusters: list[list[tuple]] = []
    for c in cands:
        cx, cy = c[0] + c[2] / 2, c[1] + c[3] / 2
        for cl in clusters:
            mx = sum(k[0] + k[2] / 2 for k in cl) / len(cl)
            my = sum(k[1] + k[3] / 2 for k in cl) / len(cl)
            if abs(cx - mx) < 0.08 and abs(cy - my) < 0.08:
                cl.append(c)
                break
        else:
            clusters.append([c])
    out = []
    for cl in clusters:
        best = max(cl, key=lambda c: c[4])
        if len(cl) >= 2 or best[4] >= _YUNET_SOLO_SCORE:
            out.append(best)
    return out


def _haar_faces(frame) -> list[tuple]:
    import cv2
    cascade = cv2.CascadeClassifier(_CASCADE)
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (640, max(2, int(640 * h / w))))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(28, 28))
    return [(x / 640.0, y / small.shape[0], fw / 640.0,
             fh / small.shape[0], 0.5) for x, y, fw, fh in faces]


def detect_faces(frame) -> tuple[list[tuple], str]:
    """(faces, detector): YuNet first, Haar only if YuNet unavailable."""
    faces = _yunet_faces(frame)
    if faces is not None:
        return faces, "yunet"
    return _haar_faces(frame), "haar"


def _sample_frames(video: str, start: float, end: float,
                   fps_sample: float):
    """Yield (t_rel, frame) decoded by ffmpeg — robust for AV1/VP9
    downloads that some OpenCV builds cannot decode at all (which
    silently produced an empty face track before)."""
    import subprocess

    import numpy as np
    width = 1280
    # Probe height via ffprobe-free trick: decode at fixed width and
    # read frame size from the first chunk using scale=-2 metadata is
    # unavailable in a raw pipe, so scale to a known 16:9-ish box only
    # after probing with cv2 properties (metadata works even when
    # decoding does not).
    src_w, src_h = 1920, 1080
    try:
        import cv2
        cap = cv2.VideoCapture(video)
        if cap.isOpened():
            src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or src_w
            src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or src_h
        cap.release()
    except Exception:  # noqa: BLE001
        pass
    height = max(2, int(round(width * src_h / src_w)) // 2 * 2)
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{start:.3f}",
           "-t", f"{max(0.1, end - start):.3f}", "-i", video,
           "-vf", f"fps={fps_sample},scale={width}:{height}",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    except OSError:
        return
    frame_bytes = width * height * 3
    i = 0
    try:
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape(
                height, width, 3)
            yield i / fps_sample, frame
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def facecam_box(samples: list[FaceSample]) -> tuple | None:
    """Static webcam rectangle, if detections cluster in one place.

    A facecam overlay sits in a fixed corner: most detections share
    near-identical centre and size. Returns the expanded box
    (x, y, w, h fractions) or None when faces roam (talking head /
    scene footage — no fixed box to lock onto)."""
    det = [s for s in samples if s.detected and s.box]
    if len(det) < 5:
        return None
    xs = sorted(s.box[0] + s.box[2] / 2 for s in det)
    ys = sorted(s.box[1] + s.box[3] / 2 for s in det)
    ws = sorted(s.box[2] for s in det)
    hs = sorted(s.box[3] for s in det)
    med = lambda v: v[len(v) // 2]  # noqa: E731
    cx, cy, mw, mh = med(xs), med(ys), med(ws), med(hs)
    if mw > 0.30:  # huge face = full-screen talking head, not overlay
        return None
    inside = [s for s in det
              if abs(s.box[0] + s.box[2] / 2 - cx) < 0.10
              and abs(s.box[1] + s.box[3] / 2 - cy) < 0.10
              and 0.6 < s.box[2] / mw < 1.7]
    if len(inside) < max(5, 0.6 * len(det)):
        return None
    # Expand face box to the plausible webcam rectangle around it.
    bw, bh = mw * 2.6, mh * 1.9
    return (min(max(cx - bw / 2, 0.0), 1.0 - bw),
            min(max(cy - bh / 2, 0.0), 1.0 - bh), bw, bh)


def _fill_facecam_gaps(samples: list[FaceSample],
                       max_gap: float = 1.5) -> list[FaceSample]:
    """Short detection misses inside an established facecam stretch
    count as face-present (the cam did not vanish for 1 second).
    Long absences stay absent — that is the honest signal the angle
    planner uses to avoid fake FACE angles on gameplay."""
    box = facecam_box(samples)
    if box is None:
        return samples
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    det_times = [s.t for s in samples if s.detected]
    out = []
    for s in samples:
        if s.detected:
            out.append(s)
            continue
        prev = max((t for t in det_times if t < s.t), default=None)
        nxt = min((t for t in det_times if t > s.t), default=None)
        if prev is not None and nxt is not None \
                and nxt - prev <= max_gap + 1e-6:
            out.append(FaceSample(s.t, cx, cy, True, box=box,
                                  score=0.0, source="facecam",
                                  detected=False))
        else:
            out.append(s)
    return out


def face_track_detailed(video: str, start: float, end: float,
                        fps_sample: float = 2.0) -> list[FaceSample]:
    """Per-sample face presence with boxes, scores and provenance."""
    samples: list[FaceSample] = []
    last = (0.5, 0.4)
    for t, frame in _sample_frames(video, start, end, fps_sample):
        faces, detector = detect_faces(frame)
        if faces:
            # Largest confident face = the creator (not a game sprite).
            x, y, w, h, score = max(faces, key=lambda f: f[2] * f[3])
            last = (x + w / 2, y + h / 2)
            samples.append(FaceSample(
                t, last[0], last[1], True, box=(x, y, w, h),
                score=score, source=detector, detected=True))
        else:
            samples.append(FaceSample(t, last[0], last[1], False))
    return _fill_facecam_gaps(samples)


def face_track(video: str, start: float, end: float,
               fps_sample: float = 2.0
               ) -> list[tuple[float, float, float, bool]]:
    """[(t_rel, center_x, center_y, found)] across [start, end).

    x/y hold the last seen face position (centre default); `found`
    says whether a usable face is actually there at that sample —
    the angle-switching planner needs the honest signal, not the
    hold."""
    return [(s.t, s.x, s.y, s.found)
            for s in face_track_detailed(video, start, end, fps_sample)]


def face_points(video: str, start: float, end: float,
                fps_sample: float = 2.0) -> list[tuple[float, float, float]]:
    """[(t_rel, center_x_fraction, center_y_fraction)] across [start, end)."""
    return [(t, x, y) for t, x, y, _f in
            face_track(video, start, end, fps_sample)]


def face_centers(video: str, start: float, end: float,
                 fps_sample: float = 2.0) -> list[tuple[float, float]]:
    """[(t_rel, center_x_fraction)] sampled across [start, end)."""
    return [(t, x) for t, x, _y in face_points(video, start, end,
                                               fps_sample)]


def smooth(points: list[tuple[float, float]],
           window: int = 3) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return points
    out = []
    for i, (t, _x) in enumerate(points):
        lo = max(0, i - window // 2)
        hi = min(len(points), lo + window)
        out.append((t, sum(p[1] for p in points[lo:hi]) / (hi - lo)))
    return out


def crop_geometry(src_w: int, src_h: int, out_w: int, out_h: int,
                  zoom: float = DEFAULT_ZOOM) -> tuple[int, int]:
    """(crop_w, crop_h) in source pixels for a zoom factor.

    zoom=1.0: full-height crop at output aspect (classic, tight).
    zoom<1: wider window (more scene; wider than output aspect, so the
    renderer pads with blurred background). zoom>1: tighter window.
    """
    zoom = min(2.0, max(0.3, zoom))
    base_w = src_h * out_w / out_h
    crop_w = int(round(base_w / zoom))
    crop_w = max(64, min(src_w, crop_w))
    crop_h = min(src_h, int(round(crop_w * out_h / out_w)))
    crop_h = max(64, crop_h)
    return crop_w, crop_h


def _piecewise(pts: list[tuple[float, float]]) -> str:
    if len(pts) > 24:
        pts = pts[::2] + [pts[-1]]
    expr = f"{pts[-1][1]:.0f}"
    for (t0, x0), (t1, x1) in reversed(list(zip(pts, pts[1:]))):
        seg = (f"if(lt(t,{t1:.2f}),{x0:.0f}+({x1 - x0:.0f})*"
               f"(t-{t0:.2f})/{max(0.01, t1 - t0):.2f},{expr})")
        expr = seg
    return f"if(lt(t,{pts[0][0]:.2f}),{pts[0][1]:.0f},{expr})"


def crop_x_expression(points: list[tuple[float, float]], src_w: int,
                      src_h: int, out_w: int, out_h: int,
                      zoom: float = DEFAULT_ZOOM) -> str:
    """ffmpeg crop x expression (in input pixels) following the face."""
    crop_w, _crop_h = crop_geometry(src_w, src_h, out_w, out_h, zoom)
    if crop_w >= src_w:
        return "0"
    max_x = src_w - crop_w

    def x_at(frac: float) -> float:
        return min(max(frac * src_w - crop_w / 2, 0), max_x)

    if not points:
        return str(int(x_at(0.5)))
    pts = [(t, x_at(f)) for t, f in smooth(points)]
    return _piecewise(pts)


def crop_y_offset(face_y_frac: float, src_h: int, crop_h: int) -> int:
    """Crop top (source pixels) keeping the face in the upper third."""
    if crop_h >= src_h:
        return 0
    # Face centre at ~38% of crop height -> headroom above.
    y = face_y_frac * src_h - crop_h * 0.38
    return int(min(max(y, 0), src_h - crop_h))


def wide_layout(face_x_frac: float, face_y_frac: float, src_w: int,
                src_h: int, crop_w: int, crop_h: int,
                out_w: int, out_h: int) -> tuple[int, int, int, int]:
    """(fg_w, fg_h, overlay_x, overlay_y) for wide mode.

    The wide crop is scaled up so the foreground fills ~72% of the
    output height (fit-width alone leaves half the frame blurred),
    centred horizontally on the face and placed with the face in the
    upper third. Visible source width stays well above the classic
    tight crop."""
    fit_h = out_w * crop_h / crop_w
    fg_h = int(round(min(out_h, max(fit_h, out_h * 0.72))))
    fg_w = int(round(crop_w * fg_h / crop_h))
    # Face position inside the (tracked) crop window, approximately.
    crop_x_med = min(max(face_x_frac * src_w - crop_w / 2, 0),
                     max(0, src_w - crop_w))
    face_in_crop = (face_x_frac * src_w - crop_x_med) / crop_w
    overlay_x = int(min(max(out_w * 0.5 - face_in_crop * fg_w,
                            out_w - fg_w), 0))
    face_y_fg = face_y_frac * fg_h
    overlay_y = int(min(max(out_h * 0.38 - face_y_fg, 0),
                        max(0, out_h - fg_h)))
    return fg_w, fg_h, overlay_x, overlay_y
