"""Animated word-by-word captions as ASS subtitles, with a style library.

Words are grouped into short lines; each word gets its own event showing the
line with the current word highlighted — the Opus/Klap caption look, burned
in by ffmpeg's ass filter. Pick a look with --caption-style; `default` is
the original clipmind style.

Style treasure: besides the 12 hand-tuned curated styles, a programmatic
catalog generates thousands of named styles (fonts x colour themes x
animations x border/size/position variants), e.g. ``neon-anton-pop-07``.
Bundled OFL fonts live in ``assets/fonts/`` (see LICENSES.md there); the
renderer passes that directory to ffmpeg's ass filter via ``fontsdir`` so
the bundled fonts work on any machine. Generated styles are rendered by
the Python ASS builder (the Rust core covers the 12 curated styles).
"""
from __future__ import annotations

import itertools
import os
import random
from dataclasses import dataclass

from .highlights import Word

FONTS_DIR = os.path.join(os.path.dirname(__file__), "assets", "fonts")


@dataclass(frozen=True)
class CaptionStyle:
    font: str = "DejaVu Sans"
    size_frac: float = 0.031        # of frame height
    primary: str = "&H00FFFFFF"     # ASS &HAABBGGRR
    highlight: str = "&H0000FFFF"
    outline_colour: str = "&H00000000"
    back_colour: str = "&H64000000"
    bold: int = -1
    italic: int = 0
    border_style: int = 1           # 1=outline+shadow, 3=opaque box
    outline: int = 4
    shadow: int = 2
    alignment: int = 2              # 2=bottom-centre, 5=centre, 8=top-centre
    margin_v_frac: float = 0.14
    uppercase: bool = True
    per_line: int = 4
    highlight_scale: int = 112      # % size of the spoken word
    animation: str = "pop"          # pop|karaoke|fade|bounce|typewriter
    spacing: int = 0                # ASS letter spacing


# The style treasure: named presets, Opus-style.
STYLES: dict[str, CaptionStyle] = {
    # Original clipmind look (white, yellow pop).
    "default": CaptionStyle(),
    # Hormozi: huge white caps, green highlight, thick outline, centre-low.
    "hormozi": CaptionStyle(size_frac=0.038, highlight="&H0000FF00",
                            outline=6, shadow=0, margin_v_frac=0.22,
                            per_line=3, highlight_scale=108),
    # Beast: massive yellow caps, red highlight, heavy shadow.
    "beast": CaptionStyle(size_frac=0.042, primary="&H0000FFFF",
                          highlight="&H000000FF", outline=7, shadow=4,
                          margin_v_frac=0.20, per_line=3,
                          highlight_scale=115),
    # Karaoke: clean white, cyan sung-word, no scaling.
    "karaoke": CaptionStyle(highlight="&H00FFFF00", outline=3, shadow=1,
                            per_line=5, highlight_scale=100),
    # Minimal: small, lowercase, no pop, subtle.
    "minimal": CaptionStyle(size_frac=0.024, highlight="&H00FFFFFF",
                            outline=2, shadow=0, uppercase=False,
                            per_line=6, highlight_scale=100,
                            margin_v_frac=0.08),
    # Neon: cyan text, magenta highlight, glow-like shadow.
    "neon": CaptionStyle(primary="&H00FFFF00", highlight="&H00FF00FF",
                         outline_colour="&H00800080", outline=3, shadow=6,
                         highlight_scale=118),
    # Pop: white on opaque black box, orange highlight, big bounce scale.
    "pop": CaptionStyle(border_style=3, back_colour="&H00000000",
                        highlight="&H000080FF", outline=2, shadow=0,
                        per_line=3, highlight_scale=130),
    # Comic: italic bold, yellow highlight, playful spacing.
    "comic": CaptionStyle(italic=-1, size_frac=0.034, outline=5,
                          highlight="&H0000FFFF", highlight_scale=120),
    # Elegant: serif, lowercase, soft gold highlight, thin outline.
    "elegant": CaptionStyle(font="DejaVu Serif", bold=0, size_frac=0.028,
                            primary="&H00F5F5F5", highlight="&H0000D7FF",
                            outline=2, shadow=1, uppercase=False,
                            per_line=5, highlight_scale=104),
    # Bold-yellow: all yellow caps, white spoken word.
    "bold-yellow": CaptionStyle(primary="&H0000FFFF",
                                highlight="&H00FFFFFF", outline=5,
                                highlight_scale=112),
    # Subtitle-classic: TV subtitle look, boxed, sentence case, long lines.
    "subtitle-classic": CaptionStyle(size_frac=0.026, border_style=3,
                                     back_colour="&H80000000",
                                     highlight="&H0000FFFF", outline=1,
                                     shadow=0, uppercase=False, per_line=7,
                                     highlight_scale=100,
                                     margin_v_frac=0.06),
    # Fire: orange text, red-hot highlight, centre screen.
    "fire": CaptionStyle(primary="&H000080FF", highlight="&H000000FF",
                         size_frac=0.036, outline=6, shadow=3,
                         alignment=5, margin_v_frac=0.05, per_line=3,
                         highlight_scale=122),
}

# ---------------------------------------------------------------------------
# The style treasure: programmatic catalog of thousands of named styles.
# fonts x themes x animations x variants(border x size x position).
# Names are deterministic: {theme}-{font}-{animation}-{variant:02d},
# e.g. neon-anton-pop-07. Every entry produces real, distinct ASS.
# ---------------------------------------------------------------------------

# (slug, ASS font family). Bundled OFL fonts first, then common system fonts.
CATALOG_FONTS: tuple[tuple[str, str], ...] = (
    ("anton", "Anton"),
    ("bebas", "Bebas Neue"),
    ("archivo", "Archivo Black"),
    ("luckiest", "Luckiest Guy"),
    ("poppins", "Poppins"),
    ("montserrat", "Montserrat"),
    ("oswald", "Oswald"),
    ("raleway", "Raleway"),
    ("playfair", "Playfair Display"),
    ("inter", "Inter"),
    ("dejavu", "DejaVu Sans"),
    ("serif", "DejaVu Serif"),
    ("liberation", "Liberation Sans"),
    ("mono", "DejaVu Sans Mono"),
)

# (slug, primary, highlight, outline_colour) — ASS &HAABBGGRR.
CATALOG_THEMES: tuple[tuple[str, str, str, str], ...] = (
    ("classic", "&H00FFFFFF", "&H0000FFFF", "&H00000000"),
    ("beast", "&H0000FFFF", "&H000000FF", "&H00000000"),
    ("neon", "&H00FFFF00", "&H00FF00FF", "&H00800080"),
    ("hormozi", "&H00FFFFFF", "&H0000FF00", "&H00000000"),
    ("fire", "&H000080FF", "&H000000FF", "&H00000000"),
    ("ice", "&H00FFFFFF", "&H00FFFF00", "&H00804000"),
    ("grape", "&H00FFFFFF", "&H00FF0080", "&H00400040"),
    ("bubblegum", "&H00C0C0FF", "&H00FFFFFF", "&H00800080"),
    ("gold", "&H0000D7FF", "&H00FFFFFF", "&H00004080"),
    ("mint", "&H00C0FFC0", "&H0000C000", "&H00004000"),
    ("sunset", "&H004080FF", "&H0000FFFF", "&H00000040"),
    ("ocean", "&H00FFC080", "&H00FFFF00", "&H00804000"),
    ("rose", "&H00E0E0FF", "&H008000FF", "&H00400040"),
    ("lime", "&H0080FF80", "&H0000FFFF", "&H00004000"),
    ("royal", "&H00FFE0C0", "&H0000A5FF", "&H00402000"),
    ("mono", "&H00FFFFFF", "&H00000000", "&H00FFFFFF"),
)

CATALOG_ANIMATIONS: tuple[str, ...] = (
    "pop", "karaoke", "fade", "bounce", "typewriter")

# Variant axes: border x size x position -> 18 numbered variants.
_VARIANT_BORDERS = ("outline", "box", "glow")
_VARIANT_SIZES = (("compact", 0.026, 5), ("standard", 0.032, 4),
                  ("huge", 0.040, 3))          # name, size_frac, per_line
_VARIANT_POSITIONS = (("low", 2, 0.14), ("centre", 5, 0.05))
_VARIANTS = tuple(itertools.product(_VARIANT_BORDERS, _VARIANT_SIZES,
                                    _VARIANT_POSITIONS))

_CATALOG: dict[str, CaptionStyle] | None = None


def _generated_style(font: str, theme: tuple, animation: str,
                     variant: tuple) -> CaptionStyle:
    _slug, primary, highlight, outline_colour = theme
    border, (_size_name, size_frac, per_line), (_pos, alignment,
                                                margin_v) = variant
    scale = {"pop": 115, "karaoke": 100, "fade": 106,
             "bounce": 125, "typewriter": 112}[animation]
    kwargs: dict = dict(
        font=font, size_frac=size_frac, primary=primary,
        highlight=highlight, outline_colour=outline_colour,
        per_line=per_line, highlight_scale=scale, animation=animation,
        alignment=alignment, margin_v_frac=margin_v)
    if border == "box":
        kwargs.update(border_style=3, back_colour="&H80000000",
                      outline=2, shadow=0)
    elif border == "glow":
        kwargs.update(outline=3, shadow=7)
    else:  # outline
        kwargs.update(outline=5, shadow=2)
    if font in ("Playfair Display", "DejaVu Serif"):
        kwargs.update(uppercase=False, bold=0)
    if font == "Luckiest Guy":
        kwargs.update(spacing=1)
    return CaptionStyle(**kwargs)


def catalog() -> dict[str, CaptionStyle]:
    """All generated styles, built once (deterministic names)."""
    global _CATALOG
    if _CATALOG is None:
        out: dict[str, CaptionStyle] = {}
        for (font_slug, font), theme, animation in itertools.product(
                CATALOG_FONTS, CATALOG_THEMES, CATALOG_ANIMATIONS):
            for i, variant in enumerate(_VARIANTS, 1):
                name = f"{theme[0]}-{font_slug}-{animation}-{i:02d}"
                out[name] = _generated_style(font, theme, animation,
                                             variant)
        _CATALOG = out
    return _CATALOG


def all_style_names() -> list[str]:
    return sorted(STYLES) + sorted(catalog())


def style_count() -> int:
    return len(STYLES) + len(catalog())


def search_styles(query: str, limit: int = 40) -> list[str]:
    """Style names containing every word of the query (case-insensitive)."""
    terms = query.lower().split()
    hits = [n for n in all_style_names()
            if all(t in n for t in terms)]
    return hits[:limit]


def random_style(seed: int | None = None) -> str:
    return random.Random(seed).choice(all_style_names())


HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: {w}
PlayResY: {h}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Clip,{font},{size},{primary},{highlight},{outline_colour},{back_colour},{bold},{italic},0,0,100,100,{spacing},0,{border_style},{outline},{shadow},{alignment},60,60,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int(seconds % 3600 // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _escape(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")").strip()


def group_lines(words: list[Word], per_line: int = 4,
                max_gap: float = 0.8) -> list[list[Word]]:
    lines, cur = [], []
    for w in words:
        if cur and (len(cur) >= per_line or w.start - cur[-1].end > max_gap):
            lines.append(cur)
            cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def get_style(name: str) -> CaptionStyle:
    if name in STYLES:
        return STYLES[name]
    generated = catalog()
    if name in generated:
        return generated[name]
    raise ValueError(
        f"unknown caption style {name!r}; {style_count()} styles exist — "
        "try --list-styles, --style-search <word> or --random-style; "
        "curated: " + ", ".join(sorted(STYLES)))


def build_ass(words: list[Word], clip_start: float, width: int = 1080,
              height: int = 1920, font: str | None = None,
              per_line: int | None = None,
              style: str = "default",
              margin_v_px: int | None = None,
              alignment: int | None = None) -> str:
    """ASS text with timestamps relative to clip_start, in a named style.

    margin_v_px/alignment override the style's caption position (fit
    framing puts captions in the solid bottom bar, below the video)."""
    st = get_style(style)  # validate first: ValueError on unknown style
    # Rust core covers the 12 curated styles; generated catalog styles
    # are built here in Python (identical ASS either way).
    if style in STYLES and margin_v_px is None and alignment is None:
        from . import rustcore

        rust = rustcore.run({
            "op": "captions", "words": [w.__dict__ for w in words],
            "clip_start": clip_start, "width": width, "height": height,
            "font": font, "per_line": per_line, "caption_style": style})
        if rust is not None and rust.get("ass"):
            return rust["ass"]
    size = max(30, int(height * st.size_frac))
    margin_v = (margin_v_px if margin_v_px is not None
                else int(height * st.margin_v_frac))
    out = [HEADER.format(
        w=width, h=height, font=font or st.font, size=size,
        primary=st.primary, highlight=st.highlight,
        outline_colour=st.outline_colour, back_colour=st.back_colour,
        bold=st.bold, italic=st.italic, border_style=st.border_style,
        outline=st.outline, shadow=st.shadow, spacing=st.spacing,
        alignment=alignment if alignment is not None else st.alignment,
        margin_v=margin_v)]
    hl = (rf"{{\c&H{st.highlight[-6:]}&\fscx{st.highlight_scale}"
          rf"\fscy{st.highlight_scale}}}")
    reset = rf"{{\c&H{st.primary[-6:]}&\fscx100\fscy100}}"
    anim = st.animation
    for line in group_lines(words, per_line=per_line or st.per_line):
        texts = [_escape(w.text) for w in line]
        if st.uppercase:
            texts = [t.upper() for t in texts]
        for idx, w in enumerate(line):
            start = w.start - clip_start
            nxt = line[idx + 1].start if idx + 1 < len(line) else w.end + 0.15
            end = max(w.end, min(nxt, w.end + 0.6)) - clip_start
            if end <= start:
                end = start + 0.1
            if anim == "karaoke":
                # Fill: spoken words stay highlighted, upcoming are plain.
                parts = [f"{hl}{t}{reset}" if j <= idx else t
                         for j, t in enumerate(texts)]
            elif anim == "typewriter":
                # Words appear one by one; current word highlighted.
                parts = [f"{hl}{t}{reset}" if j == idx else t
                         for j, t in enumerate(texts[:idx + 1])]
            elif anim == "fade":
                fade = (rf"{{\fad(90,0)\c&H{st.highlight[-6:]}&"
                        rf"\fscx{st.highlight_scale}"
                        rf"\fscy{st.highlight_scale}}}")
                parts = [f"{fade}{t}{reset}" if j == idx else t
                         for j, t in enumerate(texts)]
            elif anim == "bounce":
                big = st.highlight_scale + 20
                bounce = (rf"{{\c&H{st.highlight[-6:]}&\fscx100\fscy100"
                          rf"\t(0,120,\fscx{big}\fscy{big})"
                          rf"\t(120,280,\fscx{st.highlight_scale}"
                          rf"\fscy{st.highlight_scale})}}")
                parts = [f"{bounce}{t}{reset}" if j == idx else t
                         for j, t in enumerate(texts)]
            else:  # pop — the original look
                parts = [f"{hl}{t}{reset}" if j == idx else t
                         for j, t in enumerate(texts)]
            out.append(
                f"Dialogue: 0,{_ts(start)},{_ts(end)},Clip,,0,0,0,,"
                + " ".join(parts))
    return "\n".join(out) + "\n"


def build_ass_batch(jobs: list[dict]) -> list[str]:
    """ASS for many clips in one Rust call (process spawn paid once).

    Each job: {words, clip_start, width, height, font, per_line, style}.
    Falls back to per-clip Python build_ass when Rust is absent."""
    for job in jobs:
        get_style(job.get("style", "default"))  # validate all first
    from . import rustcore

    # Generated catalog styles are Python-only; Rust batch needs curated.
    if any(job.get("style", "default") not in STYLES for job in jobs):
        return [build_ass(job["words"], job.get("clip_start", 0.0),
                          job.get("width", 1080), job.get("height", 1920),
                          font=job.get("font"),
                          per_line=job.get("per_line"),
                          style=job.get("style", "default"))
                for job in jobs]
    rust = rustcore.run({"op": "captions_batch", "jobs": [
        {"words": [w.__dict__ for w in job["words"]],
         "clip_start": job.get("clip_start", 0.0),
         "width": job.get("width", 1080),
         "height": job.get("height", 1920),
         "font": job.get("font"),
         "per_line": job.get("per_line"),
         "caption_style": job.get("style", "default")}
        for job in jobs]})
    if rust is not None and len(rust.get("ass_list", [])) == len(jobs):
        return rust["ass_list"]
    return [build_ass(job["words"], job.get("clip_start", 0.0),
                      job.get("width", 1080), job.get("height", 1920),
                      font=job.get("font"), per_line=job.get("per_line"),
                      style=job.get("style", "default"))
            for job in jobs]
