"""clipmind CLI.

  python -m clipmind auto input.mp4 --clips 5 --outdir clips/
"""
from __future__ import annotations

import argparse
import os
import sys

from . import (captions, describe, fetch_assets, gemini, highlights,
               library, localai, render, transcribe)


def _fmt_ts(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def cmd_auto(args: argparse.Namespace) -> int:
    fetch_assets.ensure_assets()  # fonts + YuNet, graceful offline
    if getattr(args, "random_style", False):
        args.caption_style = captions.random_style()
        print(f"random caption style: {args.caption_style}")
    try:
        captions.get_style(args.caption_style)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not 0.3 <= args.fill <= 1.0:
        print(f"error: --fill must be 0.3-1.0, got {args.fill}",
              file=sys.stderr)
        return 2
    args.reframe_mode = "track"
    if getattr(args, "reframe", None):
        if args.reframe == "pad":
            args.framing = "pad"
        else:
            args.framing = "crop"
            args.reframe_mode = args.reframe
    if not os.path.exists(args.input):
        print(f"error: no such file: {args.input}", file=sys.stderr)
        return 2
    info = transcribe.probe(args.input)
    print(f"input: {info['width']}x{info['height']} "
          f"{info['duration']:.0f}s")

    print(f"transcribing (whisper {args.model}, local CPU)...")
    words = transcribe.transcribe(args.input, model_size=args.model,
                                  language=args.language)
    print(f"  {len(words)} words")
    if not words:
        print("error: no speech found — clipmind needs spoken audio",
              file=sys.stderr)
        return 1

    clips = None
    brain_clips = None

    def brain(top_n):
        print("scoring highlights locally "
              "(energy + scene cuts + transcript)...")
        energy = transcribe.audio_energy(args.input)
        scenes = transcribe.scene_changes(args.input)
        return highlights.find_highlights(
            words, energy=energy, scenes=scenes, top_n=top_n,
            min_dur=args.min_dur, max_dur=args.max_dur)

    use_localai = args.ai == "localai" or (args.ai == "auto"
                                           and localai.available())
    if use_localai:
        print("asking our own local AI to pick the best moments "
              "(on this machine, no API key)...")
        try:
            brain_clips = brain(args.clips * 3)
            clips = localai.pick_clips(words, top_n=args.clips,
                                       min_dur=args.min_dur,
                                       max_dur=args.max_dur,
                                       brain_clips=brain_clips)
            if localai.LAST_INFERENCE_SECONDS is not None:
                print(f"  local AI inference: "
                      f"{localai.LAST_INFERENCE_SECONDS:.0f}s")
        except Exception as exc:  # noqa: BLE001 - fall back, never die
            print(f"  local AI failed ({exc}); using brain scoring")
            clips = brain_clips[:args.clips] if brain_clips else None
    if clips is None and args.ai == "gemini":
        print("asking Gemini to pick the best moments...")
        try:
            clips = gemini.pick_clips(words, top_n=args.clips,
                                      min_dur=args.min_dur,
                                      max_dur=args.max_dur)
        except Exception as exc:  # noqa: BLE001 - fall back, never die
            print(f"  Gemini failed ({exc}); using local scoring instead")
            clips = None
    if clips is None:
        clips = brain_clips[:args.clips] if brain_clips else brain(args.clips)
    if not clips:
        print("error: no candidate clips found", file=sys.stderr)
        return 1

    print(f"\n{'#':<3}{'score':<7}{'range':<15}{'len':<6}hook")
    for i, c in enumerate(clips, 1):
        print(f"{i:<3}{c.score:<7.1f}"
              f"{_fmt_ts(c.start)}-{_fmt_ts(c.end):<9}"
              f"{c.duration:<6.0f}{c.hook}"
              + (f"  [{', '.join(c.reasons)}]" if c.reasons else ""))

    descriptions = describe.make_descriptions(
        clips, use_llm=use_localai and localai.available())
    # All caption files in one Rust call (spawn paid once), when possible.
    # Fit framing positions captions in the bottom bar inside render_clip.
    ass_texts = [None] * len(clips)
    if not args.no_captions and not args.tighten \
            and args.framing not in ("fit", "angles"):
        out_w, out_h = render.SIZES[args.size]
        ass_texts = captions.build_ass_batch([
            {"words": c.words, "clip_start": c.start, "width": out_w,
             "height": out_h, "style": args.caption_style}
            for c in clips])
    os.makedirs(args.outdir, exist_ok=True)
    rendered = []
    for i, (c, desc) in enumerate(zip(clips, descriptions), 1):
        name = f"clip{i:02d}-score{int(c.score)}.mp4"
        out = os.path.join(args.outdir, name)
        print(f"rendering {name} ...")
        render.render_clip(
            args.input, c, out, size=args.size, logo=args.logo,
            captions=not args.no_captions, hook=not args.no_hook,
            tighten=args.tighten, reframe_mode=args.reframe_mode,
            framing=args.framing, bg_color=args.bg_color,
            fill=args.fill, angle_pace=args.angle_pace,
            zoom=args.zoom,
            src_w=info["width"], src_h=info["height"],
            caption_style=args.caption_style, ass_text=ass_texts[i - 1])
        rendered.append(out)
        desc_path = os.path.splitext(out)[0] + ".txt"
        with open(desc_path, "w") as f:
            f.write(desc)
        print(f"  -> {out} ({os.path.getsize(out) / 1e6:.1f} MB)")
        print(f"  description ({desc_path}):")
        for line in desc.strip().splitlines():
            print(f"    {line}")
    if not args.no_library:
        project = library.save_project(
            args.input, clips, rendered, descriptions,
            caption_style=args.caption_style, ai_mode=args.ai)
        print(f"\nsaved to library: {project}")
    print("\ndone.")
    return 0


def cmd_library() -> int:
    projects = library.list_projects()
    if not projects:
        print("library is empty — run: clipmind auto <video>")
        return 0
    for p in projects:
        clips = p.get("clips", [])
        top = max((c.get("score", 0) for c in clips), default=0)
        print(f"{p['project']}  source={p.get('source')}  "
              f"clips={len(clips)}  top-score={top:.0f}  "
              f"style={p.get('caption_style')}  ai={p.get('ai_mode')}")
        for c in clips:
            print(f"    {c['file']}  score {c['score']:.1f}  "
                  f"{_fmt_ts(c['start'])}-{_fmt_ts(c['end'])}  {c['hook']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="clipmind",
        description="Opus Clip-style AI clipper that runs 100% locally. "
                    "Free, no API keys, no uploads.")
    parser.add_argument("--library", action="store_true",
                        help="list past projects in the library and exit")
    parser.add_argument("--list-styles", action="store_true",
                        help="list caption styles (count + curated + "
                             "sample) and exit")
    parser.add_argument("--style-search", metavar="WORD", default=None,
                        help="search the caption style catalog, e.g. "
                             "--style-search 'neon anton'")
    parser.add_argument("--random-style", action="store_true",
                        help="print a random caption style name and exit "
                             "(in `auto`: render with a random style)")
    sub = parser.add_subparsers(dest="command")
    auto = sub.add_parser("auto", help="find + render the best clips")
    auto.add_argument("input", help="long video file")
    auto.add_argument("--clips", type=int, default=5)
    auto.add_argument("--ai",
                      choices=["auto", "localai", "gemini", "local"],
                      default="auto",
                      help="auto = our local AI if its model is present, "
                           "else brain scoring; localai = local LLM; "
                           "gemini = Gemini API; local = brain only")
    auto.add_argument("--outdir", default="clips")
    auto.add_argument("--size", choices=list(render.SIZES), default="9:16")
    auto.add_argument("--model", default="base",
                      choices=["tiny", "base", "small", "medium"],
                      help="whisper model (bigger = slower, better)")
    auto.add_argument("--language", default=None,
                      help="force language code, e.g. en / hi (auto if unset)")
    auto.add_argument("--min-dur", type=float, default=15.0)
    auto.add_argument("--max-dur", type=float, default=60.0)
    auto.add_argument("--logo", default=None, help="brand logo PNG overlay")
    auto.add_argument("--caption-style", default="default",
                      help="caption look: a curated name or any of the "
                           "thousands of catalog styles, e.g. "
                           "neon-anton-pop-07 (see --list-styles / "
                           "--style-search / --random-style)")
    auto.add_argument("--random-style", action="store_true",
                      help="render with a random catalog caption style "
                           "(chosen name is printed)")
    auto.add_argument("--no-library", action="store_true",
                      help="do not save this run to the project library")
    auto.add_argument("--no-captions", action="store_true")
    auto.add_argument("--no-hook", action="store_true")
    auto.add_argument("--tighten", action="store_true",
                      help="cut silences longer than 0.6s")
    auto.add_argument("--framing", choices=list(render.FRAMINGS),
                      default="fit",
                      help="fit (default: video scaled to --fill of "
                           "canvas height, small solid bars, symmetric "
                           "side crop, no blur); angles = smart camera "
                           "switching FACE (speaking) <-> SCENE "
                           "(gameplay/pause) by itself; crop = "
                           "face-tracked crop; pad = blurred bars")
    auto.add_argument("--angle-pace",
                      choices=["calm", "normal", "fast"],
                      default="normal",
                      help="angles framing only: how often the camera "
                           "switches angle (calm 5-9s, normal 3.5-7s, "
                           "fast 2.5-5s per angle)")
    auto.add_argument("--fill", type=float, default=0.58,
                      help="fit framing: video height as a fraction of "
                           "the canvas, 0.3-1.0 (default 0.58). Smaller "
                           "bars = more side crop: 0.58 keeps ~55%% of "
                           "a 16:9 frame's width, 0.32 keeps the whole "
                           "frame with big bars, 1.0 is full-bleed")
    auto.add_argument("--bg-color", default="black",
                      help="fit-mode bar colour: name or #RRGGBB "
                           "(default black)")
    auto.add_argument("--reframe", choices=["track", "center", "pad"],
                      default=None,
                      help="legacy alias: pad=--framing pad, "
                           "track/center=--framing crop")
    auto.add_argument("--zoom", type=float, default=0.55,
                      help="crop framing only: 0.55 wide, 0.8 mildly "
                           "wide, 1.0 classic tight 9:16 crop, 1.2 tighter")
    auto.set_defaults(func=cmd_auto)
    args = parser.parse_args(argv)
    if args.list_styles:
        print(f"{captions.style_count()} caption styles "
              f"({len(captions.STYLES)} curated + "
              f"{len(captions.catalog())} generated catalog)")
        print("\ncurated:")
        for name in sorted(captions.STYLES):
            st = captions.STYLES[name]
            print(f"  {name:<18} font={st.font}  "
                  f"highlight={st.highlight}  per-line={st.per_line}")
        print("\ngenerated catalog sample "
              "(theme-font-animation-variant):")
        sample = sorted(captions.catalog())
        for name in sample[::max(1, len(sample) // 12)][:12]:
            st = captions.get_style(name)
            print(f"  {name:<28} font={st.font}  "
                  f"anim={st.animation}")
        print("\nfind more: --style-search 'neon anton'   "
              "surprise me: --random-style")
        return 0
    if args.style_search:
        hits = captions.search_styles(args.style_search)
        print(f"{len(hits)} style(s) matching {args.style_search!r}"
              + (" (showing first 40)" if len(hits) == 40 else ""))
        for name in hits:
            st = captions.get_style(name)
            print(f"  {name:<28} font={st.font}  anim={st.animation}")
        return 0
    if args.random_style and not getattr(args, "func", None):
        print(captions.random_style())
        return 0
    if args.library:
        return cmd_library()
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
