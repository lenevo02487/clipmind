"""Render one clip in a single ffmpeg pass.

Framing (default "fit"): source scaled to --fill of the canvas height
(default 0.58, so bars are much smaller than whole-frame fit) with a
symmetric centre crop for the overflowing width — NO blur; solid colour
bars top/bottom hold the hook headline (top) and animated captions
(bottom). Smaller bars = more side crop (see reframe.fill_layout);
--fill 0.32 keeps the whole frame, --fill 1.0 is full-bleed. Options:
"crop" = face-tracked crop (--zoom applies), "pad" = blurred bars.
Pipeline: (optional silence-cut concat) -> framing -> burned animated
captions -> hook text -> logo -> loudnorm.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import textwrap

from . import angles as angles_mod
from . import reframe
from .captions import FONTS_DIR, build_ass
from .highlights import Clip, Word

SIZES = {"9:16": (1080, 1920), "1:1": (1080, 1080), "16:9": (1920, 1080)}
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FRAMINGS = ("fit", "crop", "pad", "angles")
ANGLE_FADE = 0.4  # seconds of zoom/fade transition between angles


def sanitize_bg_color(color: str) -> str:
    """ffmpeg pad colour: named colour or #RRGGBB / 0xRRGGBB. Nothing else
    reaches the filter graph."""
    color = (color or "black").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", color):
        return "0x" + color[1:]
    if re.fullmatch(r"0x[0-9a-fA-F]{6}", color):
        return color
    if re.fullmatch(r"[A-Za-z]+", color):
        return color.lower()
    raise ValueError(f"invalid --bg-color {color!r} "
                     "(use a colour name or #RRGGBB)")


def fit_filter(vsrc: str, src_w: int, src_h: int, out_w: int, out_h: int,
               bg_color: str = "black",
               fill: float = reframe.DEFAULT_FILL) -> str:
    """Filter fragment: scaled to fill-height, symmetric centre crop,
    solid bars. No blur. fill<=~0.32 on 16:9 keeps the whole frame."""
    fg_w, fg_h, pad_x, pad_y, crop_w, crop_h = reframe.fill_layout(
        src_w, src_h, out_w, out_h, fill)
    crop = ""
    if crop_w < src_w or crop_h < src_h:
        crop = (f"crop={crop_w}:{crop_h}:"
                f"x={(src_w - crop_w) // 2}:y={(src_h - crop_h) // 2},")
    return (f"{vsrc}{crop}scale={fg_w}:{fg_h},"
            f"pad={out_w}:{out_h}:{pad_x}:{pad_y}:"
            f"color={sanitize_bg_color(bg_color)}[vr]")


def fit_caption_margin(src_w: int, src_h: int, out_w: int,
                       out_h: int,
                       fill: float = reframe.DEFAULT_FILL) -> int:
    """ASS MarginV placing captions in the bottom bar, below the video."""
    _fg_w, fg_h, _pad_x, pad_y, _cw, _ch = reframe.fill_layout(
        src_w, src_h, out_w, out_h, fill)
    bottom_bar = out_h - (pad_y + fg_h)
    if bottom_bar <= 0:  # fill=1.0: no bar, captions over the video
        return int(out_h * 0.10)
    return max(40, bottom_bar - int(out_h * 0.115))


def detect_silences(video: str, start: float, end: float,
                    min_silence: float = 0.6) -> list[tuple[float, float]]:
    proc = subprocess.run(
        ["ffmpeg", "-v", "info", "-ss", str(start), "-t", str(end - start),
         "-i", video, "-af",
         f"silencedetect=noise=-35dB:d={min_silence}", "-f", "null", "-"],
        capture_output=True, text=True)
    silences, cur = [], None
    for line in proc.stderr.splitlines():
        if "silence_start:" in line:
            cur = float(line.split("silence_start:")[1].split()[0])
        elif "silence_end:" in line and cur is not None:
            sil_end = float(line.split("silence_end:")[1].split()[0])
            silences.append((max(start, start + cur),
                             min(end, start + sil_end)))
            cur = None
    return silences


def keep_segments(start: float, end: float,
                  silences: list[tuple[float, float]],
                  pad: float = 0.12) -> list[tuple[float, float]]:
    """Speech segments to keep after removing silences (source timeline)."""
    keeps, cursor = [], start
    for s0, s1 in silences:
        cut0, cut1 = s0 + pad, s1 - pad
        if cut0 > cursor and cut1 > cut0:
            keeps.append((cursor, cut0))
            cursor = cut1
    if cursor < end:
        keeps.append((cursor, end))
    return [(a, b) for a, b in keeps if b - a > 0.15] or [(start, end)]


def remap_time(t: float, keeps: list[tuple[float, float]],
               clip_start: float) -> float:
    """Map a source-timeline time onto the tightened clip timeline."""
    removed = 0.0
    prev_end = clip_start
    for a, b in keeps:
        removed += max(0.0, a - prev_end)
        if t <= b:
            return max(0.0, t - clip_start - removed)
        prev_end = b
    return max(0.0, t - clip_start - removed)


def _ass_events(ass: str) -> list[tuple[float, str]]:
    """[(start_seconds, Dialogue line)] from ASS text."""
    out = []
    for line in ass.splitlines():
        if line.startswith("Dialogue:"):
            parts = line.split(",", 3)
            h, m, s = parts[1].split(":")
            out.append((int(h) * 3600 + int(m) * 60 + float(s), line))
    return out


def merge_angle_ass(bar_ass: str, overlay_ass: str,
                    segments: list) -> str:
    """One ASS: captions sit in the bottom bar during SCENE angle and
    overlay the frame bottom during FACE angle. Both inputs carry the
    same events; each event is taken from the file matching the angle
    active at its start time."""
    bar_head = bar_ass.split("[Events]")[0]
    overlay_style = next(
        (ln for ln in overlay_ass.splitlines()
         if ln.startswith("Style: Clip,")), None)
    if overlay_style:
        bar_head = bar_head.replace(
            "[Events]", "")  # header only; events rebuilt below
        bar_head += overlay_style.replace("Style: Clip,",
                                           "Style: ClipFace,", 1) + "\n\n"
    events = []
    overlay_events = dict(_ass_events(overlay_ass))
    for start, line in _ass_events(bar_ass):
        if angles_mod.angle_at(segments, start) == angles_mod.FACE:
            alt = overlay_events.get(start, line)
            events.append(alt.replace(",Clip,", ",ClipFace,", 1))
        else:
            events.append(line)
    return (bar_head + "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, "
            "MarginV, Effect, Text\n" + "\n".join(events) + "\n")


def angles_filter(video: str, clip: Clip, words: list,
                  src_w: int, src_h: int, out_w: int, out_h: int,
                  bg_color: str, fill: float, pace: str
                  ) -> tuple[list[str], str, list]:
    """Filter chain fragments for --framing angles.

    Returns (chain, out_label, segments). Each angle segment renders
    from the same input (already seeked to clip.start): FACE = tight
    face-tracked full-bleed crop, SCENE = wide fit with solid bars.
    Segments overlap by ANGLE_FADE and join with xfade, so the camera
    glides between angles instead of jump-cutting; total duration
    stays exactly clip.duration.
    """
    from . import transcribe

    rel_words = [Word(w.text, w.start - clip.start, w.end - clip.start)
                 for w in words]
    detailed = reframe.face_track_detailed(video, clip.start, clip.end)
    track = [(s.t, s.x, s.y, s.found) for s in detailed]
    try:
        energy_all = transcribe.audio_energy(video)
        i0 = int(clip.start / 0.5)
        energy = energy_all[i0:i0 + int(clip.duration / 0.5) + 2]
    except Exception:  # noqa: BLE001 - energy is a hint, never fatal
        energy = None
    segments = angles_mod.plan_angles(rel_words, energy, track,
                                      clip.duration, pace=pace)

    # Only samples where a face is actually present may steer the
    # crop; held positions from absent stretches must not.
    points = [(s.t, s.x) for s in detailed if s.found]
    found_y = sorted(s.y for s in detailed if s.found)
    face_y = found_y[len(found_y) // 2] if found_y else 0.4
    crop_w, crop_h = reframe.crop_geometry(src_w, src_h, out_w, out_h,
                                           zoom=1.0)
    crop_y = reframe.crop_y_offset(face_y, src_h, crop_h)

    chain: list[str] = []
    labels = []
    for i, seg in enumerate(segments):
        # Render fade-overlap into the next segment's territory so
        # xfade can blend; last segment ends exactly at clip end.
        seg_end = seg.end if i == len(segments) - 1 \
            else min(clip.duration, seg.end + ANGLE_FADE)
        trim = (f"[0:v]trim={seg.start:.3f}:{seg_end:.3f},"
                f"setpts=PTS-STARTPTS,fps=30,setsar=1")
        if seg.angle == angles_mod.FACE and crop_w < src_w:
            # Crop-x expression in this segment's own timeline.
            seg_expr = reframe.crop_x_expression(
                [(t - seg.start, x) for t, x in points],
                src_w, src_h, out_w, out_h, zoom=1.0)
            frag = (f"{trim},crop={crop_w}:{crop_h}:x='{seg_expr}':"
                    f"y={crop_y},scale={out_w}:{out_h},"
                    f"format=yuv420p[ang{i}]")
        elif seg.angle == angles_mod.FACE:
            frag = f"{trim},scale={out_w}:{out_h},format=yuv420p[ang{i}]"
        else:
            frag = fit_filter(trim + ",", src_w, src_h, out_w, out_h,
                              bg_color, fill).replace("[vr]", f"[ang{i}]")
            frag = frag.replace(f"[ang{i}]",
                                f",fps=30,format=yuv420p[ang{i}]")
        chain.append(frag)
        labels.append(f"[ang{i}]")

    if len(segments) == 1:
        return chain, labels[0], segments
    cur = labels[0]
    offset = segments[0].duration - ANGLE_FADE
    for i in range(1, len(segments)):
        out_label = "[vr]" if i == len(segments) - 1 else f"[xf{i}]"
        chain.append(
            f"{cur}{labels[i]}xfade=transition=fade:"
            f"duration={ANGLE_FADE}:offset={max(0.0, offset):.3f}"
            f"{out_label}")
        cur = out_label
        offset += segments[i].duration - ANGLE_FADE
    return chain, "[vr]", segments


def render_clip(video: str, clip: Clip, out_path: str, size: str = "9:16",
                logo: str | None = None, captions: bool = True,
                hook: bool = True, tighten: bool = False,
                reframe_mode: str = "track",
                src_w: int = 1920, src_h: int = 1080,
                caption_style: str = "default",
                ass_text: str | None = None,
                zoom: float = reframe.DEFAULT_ZOOM,
                framing: str = "fit",
                bg_color: str = "black",
                fill: float = reframe.DEFAULT_FILL,
                angle_pace: str = "normal") -> str:
    if framing not in FRAMINGS:
        raise ValueError(f"unknown framing {framing!r}; "
                         f"choose from: {', '.join(FRAMINGS)}")
    if not 0.3 <= fill <= 1.0:
        raise ValueError(f"--fill must be 0.3-1.0, got {fill}")
    out_w, out_h = SIZES[size]
    fit_pad_y = reframe.fill_layout(src_w, src_h, out_w, out_h, fill)[3]
    words = clip.words
    keeps = None
    angle_segments = None
    if tighten and framing != "angles":
        silences = detect_silences(video, clip.start, clip.end)
        keeps = keep_segments(clip.start, clip.end, silences)

    with tempfile.TemporaryDirectory() as td:
        chain: list[str] = []
        if keeps and len(keeps) > 1:
            parts = []
            for i, (a, b) in enumerate(keeps):
                parts.append(
                    f"[0:v]trim={a - clip.start:.3f}:{b - clip.start:.3f},"
                    f"setpts=PTS-STARTPTS[v{i}]")
                parts.append(
                    f"[0:a]atrim={a - clip.start:.3f}:{b - clip.start:.3f},"
                    f"asetpts=PTS-STARTPTS[a{i}]")
            join = "".join(f"[v{i}][a{i}]" for i in range(len(keeps)))
            parts.append(f"{join}concat=n={len(keeps)}:v=1:a=1[vc][ac]")
            chain.extend(parts)
            vsrc, asrc = "[vc]", "[ac]"
            # Remap caption words onto the tightened timeline.
            words = [Word(w.text,
                          clip.start + remap_time(w.start, keeps, clip.start),
                          clip.start + remap_time(w.end, keeps, clip.start))
                     for w in words]
        else:
            vsrc, asrc = "[0:v]", "[0:a]"

        if framing == "angles":
            # Camera switches FACE <-> SCENE by itself (see angles.py).
            frags, _label, angle_segments = angles_filter(
                video, clip, words, src_w, src_h, out_w, out_h,
                bg_color, fill, angle_pace)
            chain.extend(frags)
            if _label != "[vr]":
                chain.append(f"{_label}null[vr]")
        elif framing == "fit":
            # Small solid bars, symmetric side crop, no blur.
            chain.append(fit_filter(vsrc, src_w, src_h, out_w, out_h,
                                    bg_color, fill))
        elif framing == "pad" and out_w < out_h:
            chain.append(
                f"{vsrc}split[fg][bg];"
                f"[bg]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
                f"crop={out_w}:{out_h},gblur=sigma=40,eq=brightness=-0.15[bgb];"
                f"[fg]scale={out_w}:-2[fgs];"
                f"[bgb][fgs]overlay=(W-w)/2:(H-h)/2[vr]")
        else:
            if reframe_mode == "track" and not (keeps and len(keeps) > 1):
                fpoints = [(s.t, s.x, s.y) for s in
                           reframe.face_track_detailed(
                               video, clip.start, clip.end) if s.found]
            else:
                fpoints = []
            points = [(t, x) for t, x, _y in fpoints]
            face_x = (sorted(p[1] for p in fpoints)[len(fpoints) // 2]
                      if fpoints else 0.5)
            face_y = (sorted(p[2] for p in fpoints)[len(fpoints) // 2]
                      if fpoints else 0.4)
            crop_w, crop_h = reframe.crop_geometry(
                src_w, src_h, out_w, out_h, zoom)
            x_expr = reframe.crop_x_expression(
                points, src_w, src_h, out_w, out_h, zoom=zoom)
            if crop_w / crop_h > out_w / out_h + 0.01:
                # Wide mode: crop shows more scene than 9:16 allows;
                # foreground over blurred background, face upper-third.
                fg_w, fg_h, overlay_x, overlay_y = reframe.wide_layout(
                    face_x, face_y, src_w, src_h, crop_w, crop_h,
                    out_w, out_h)
                chain.append(
                    f"{vsrc}split[fg][bg];"
                    f"[bg]scale={out_w}:{out_h}:"
                    f"force_original_aspect_ratio=increase,"
                    f"crop={out_w}:{out_h},gblur=sigma=40,"
                    f"eq=brightness=-0.15[bgb];"
                    f"[fg]crop={crop_w}:{crop_h}:x='{x_expr}':y=0,"
                    f"scale={fg_w}:{fg_h}[fgs];"
                    f"[bgb][fgs]overlay={overlay_x}:{overlay_y}[vr]")
            elif crop_w < src_w or crop_h < src_h:
                crop_y = reframe.crop_y_offset(face_y, src_h, crop_h)
                chain.append(
                    f"{vsrc}crop={crop_w}:{crop_h}:x='{x_expr}':"
                    f"y={crop_y},scale={out_w}:{out_h}[vr]")
            else:
                chain.append(f"{vsrc}scale={out_w}:{out_h}[vr]")

        cur = "[vr]"
        if captions and words:
            if framing == "angles" and angle_segments:
                # Bar captions on SCENE angle, overlay on FACE angle.
                bar_ass = build_ass(
                    words, clip.start, out_w, out_h, style=caption_style,
                    margin_v_px=fit_caption_margin(src_w, src_h,
                                                   out_w, out_h, fill),
                    alignment=2)
                overlay_ass = build_ass(words, clip.start, out_w, out_h,
                                        style=caption_style)
                ass = merge_angle_ass(bar_ass, overlay_ass,
                                      angle_segments)
            elif framing == "fit":
                # Captions in the solid bottom bar, below the video.
                ass = build_ass(
                    words, clip.start, out_w, out_h, style=caption_style,
                    margin_v_px=fit_caption_margin(src_w, src_h,
                                                   out_w, out_h, fill),
                    alignment=2)
            else:
                # Pre-generated ASS (batch Rust call) only fits the
                # untightened timeline; tightened words remapped above.
                ass = ass_text if (ass_text is not None and not keeps) \
                    else build_ass(words, clip.start, out_w, out_h,
                                   style=caption_style)
            open(os.path.join(td, "captions.ass"), "w").write(ass)
            # Bundled OFL fonts (Anton, Bebas, ...) via fontsdir so
            # catalog styles render identically on any machine.
            fontsdir = FONTS_DIR.replace("\\", "/").replace(":", "\\:")
            chain.append(f"{cur}ass=captions.ass:fontsdir={fontsdir}[vcap]")
            cur = "[vcap]"
        if hook and clip.hook:
            hook_text = "\n".join(textwrap.wrap(clip.hook, 18)[:2])
            open(os.path.join(td, "hook.txt"), "w").write(hook_text)
            opening_scene = framing == "fit" or (
                framing == "angles" and angle_segments
                and angles_mod.angle_at(angle_segments, 1.0)
                == angles_mod.SCENE)
            if opening_scene and fit_pad_y > 160:
                # Hook headline centred in the solid top bar, no box.
                hook_pos = f"x=(w-text_w)/2:y=({fit_pad_y}-text_h)/2"
                hook_box = ""
            else:
                hook_pos = "x=(w-text_w)/2:y=h*0.07"
                hook_box = "box=1:boxcolor=black@0.55:boxborderw=18:"
            chain.append(
                f"{cur}drawtext=fontfile={FONT}:textfile=hook.txt:"
                f"fontsize={int(out_h * 0.042)}:fontcolor=white:"
                f"borderw=3:bordercolor=black:{hook_box}{hook_pos}:"
                f"enable='lt(t,3)'[vhook]")
            cur = "[vhook]"
        if logo:
            logo_y = fit_pad_y + 40 if framing in ("fit", "angles") else 40
            chain.append(
                f"[1:v]scale=240:-1[logo];"
                f"{cur}[logo]overlay=W-w-40:{logo_y}[vout]")
            cur = "[vout]"
        chain.append(f"{asrc}loudnorm=I=-14:TP=-1.5:LRA=11[aout]")

        script = os.path.join(td, "filter.txt")
        open(script, "w").write(";\n".join(chain))
        cmd = ["ffmpeg", "-y", "-v", "error",
               "-ss", f"{clip.start:.3f}", "-t", f"{clip.duration:.3f}",
               "-i", os.path.abspath(video)]
        if logo:
            cmd += ["-i", os.path.abspath(logo)]
        cmd += ["-filter_complex_script", script,
                "-map", cur, "-map", "[aout]",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                "-movflags", "+faststart", os.path.abspath(out_path)]
        subprocess.run(cmd, check=True, cwd=td)
    return out_path
