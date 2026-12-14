# clipmind

**Opus Clip-style AI clipper that runs 100% on your machine.** Point it at a
long video; it finds the best moments, scores them, reframes them vertical
following the speaker's face, and burns animated word-by-word captions.

No subscription. No uploads — your footage never leaves your computer.
Opus Clip charges $15–29/month for this; clipmind is free and
open-source (MIT).

**Our own AI, on your machine.** Opus Clip runs its own AI
(ClipAnything) on its servers and charges monthly. clipmind runs its own
AI on *your* computer — a small open-source LLM
([Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF),
Apache-2.0, GGUF Q4_K_M ~1.9 GB) via llama.cpp. **No API key. No cloud.
No uploads. Zero cost, ever.** It reads the timestamped transcript and
picks moments, writes hooks, and scores virality like a human editor;
the final score averages the LLM's judgement with the signal brain's
energy/hook score.

```bash
.venv/bin/pip install llama-cpp-python
mkdir -p models
curl -L -o models/qwen2.5-3b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf
.venv/bin/python -m clipmind auto long-video.mp4 --clips 5  # auto-uses local AI
```

Needs ~3 GB free RAM while it thinks; on a modest CPU the AI step takes
roughly 1–4 minutes per video (transcription and rendering are separate).
Any GGUF instruct model works via `CLIPMIND_MODEL=/path/to/model.gguf`.

**Three brains, your choice:**

- **Local AI (default when the model is present)** — our own LLM above.
  100% offline, no key, works forever.
- **Brain mode (`--ai local`, always available)** — the signal-scoring
  brain in `clipmind/brain.py`: hook/question/emotion/number signals in
  English, Hindi and Hinglish, audio-energy dynamics, pacing and
  completeness, combined into a 0-100 virality score; the best
  non-overlapping set is chosen by weighted interval scheduling (dynamic
  programming), not greedy picking. Instant, no model download.
- **Gemini mode (`--ai gemini`, optional)** — set a free Gemini API key
  and Gemini picks moments instead. Only transcript text is sent, never
  your video. You never *need* this; the local AI replaces it.

If the local AI or Gemini fails for any reason, clipmind falls back to
brain scoring — a render never dies.

## Quickstart

Needs Python 3.9+ and `ffmpeg` on PATH.

```bash
git clone <this-repo> && cd clipmind
python -m venv .venv && .venv/bin/pip install -e .

> First run downloads the bundled caption fonts (~1.5 MB, SIL OFL) and the
> YuNet face model (228 KB, MIT) from their official sources
> (`python -m clipmind.fetch_assets` to fetch manually). Offline, ClipMind
> falls back to system fonts and Haar face detection.


.venv/bin/python -m clipmind auto long-video.mp4 --clips 5 --outdir clips/
```

First run downloads the Whisper `base` model (~145 MB, one time). After
that everything works offline. Transcripts are cached, so re-runs on the
same video skip transcription.

Output:

```
#  score  range          len   hook
1  90.0   02:25-02:45    21    WHAT IS THIS PLACE  [2 hook words in opening, opens with a question, 7 charged words, 3 questions, complete thought]
2  88.6   00:20-00:42    22    OH MY GOSH, WHAT IS THIS  [2 hook words in opening, opens with a question, 5 charged words, 3 questions, audio energy peak, complete thought]
3  77.1   01:53-02:16    23    WAIT WAIT NOLAN TURN AROUND  [3 hook words in opening, opens with a question, 4 charged words, complete thought]
```

## Features (vs Opus Clip)

| Opus Clip feature | clipmind |
|---|---|
| ClipAnything — AI finds best moments | ✅ brain.py: transcript + audio-energy scoring, weighted interval scheduling |
| Virality Score 0–100 | ✅ hook, pacing, energy, completeness |
| Animated word-by-word captions | ✅ current word highlighted, burned in |
| Caption style library | ✅ **20,172 styles**: 12 hand-tuned curated (hormozi, beast, karaoke, neon, pop, comic, elegant, fire…) + 20,160 generated catalog styles (14 fonts × 16 colour themes × 5 animations × 18 border/size/position variants), e.g. `neon-anton-pop-07`. Bundled OFL fonts (Anton, Bebas Neue, Archivo Black, Luckiest Guy, Poppins, Montserrat, Oswald, Raleway, Playfair Display, Inter). Browse: `--list-styles`, `--style-search 'neon anton'`, `--random-style` |
| Ready-to-post description + hashtags | ✅ `.txt` beside every clip (local AI writes it, template fallback) |
| Project library | ✅ every run saved under `library/` with clips, frames, descriptions, `metadata.json`; browse with `--library` |
| Framing | ✅ **fit (default): small solid bars** — video scaled to `--fill` of canvas height (default 0.58 → 1114px tall, 403px bars instead of 656px), symmetric side crop, NO blur, hook in top bar, captions in bottom bar; `--fill 0.32` keeps the whole frame with big bars, `--fill 1.0` full-bleed; `--framing crop` face-tracked crop (`--zoom`), `--framing pad` blurred bars; **`--framing angles`** smart camera switching (below) |
| AI hook text overlay | ✅ opening line as big text, first 3 s; hooks validated against the transcript (invented words / one-word hooks are rebuilt from the strongest real phrase) |
| Filler / silence removal | ✅ `--tighten` cuts silences > 0.6 s |
| Multi-size output | ✅ `--size 9:16 \| 1:1 \| 16:9` |
| Brand logo overlay | ✅ `--logo brand.png` |
| Price | **Free, MIT** (Opus: $15–29/mo, watermark on free tier) |
| AI moment-picking | ✅ **our own local LLM** (Qwen2.5-3B, no key) + signal brain; Gemini optional |
| Your footage uploaded to a cloud | **Never** — everything local; optional Gemini mode sends transcript text only |

## Rust core (speed)

The hot paths — brain scoring, audio-energy from WAV, ASS caption
generation for the 12 curated styles (the 20,160 generated catalog
styles are built by the identical Python builder), hook validation — also exist as a small
Rust binary, `clipmind-core` (JSON in, JSON out). Build it once and the
Python CLI uses it automatically; without it, the identical Python
implementation runs instead. Same scores, same captions (parity is
enforced by `tests/test_rustcore.py`; force Python with
`CLIPMIND_NO_RUST=1`, point at a binary elsewhere with `CLIPMIND_CORE=`).

```bash
# one-time: install Rust if needed (https://rustup.rs), then:
cd rust/clipmind-core && cargo build --release
```

Measured on this repo's demo machine (median of 15, Rust numbers include
process spawn + JSON, exactly what the CLI pays;
`benchmarks/bench_core.py`):

| task | Python | Rust | speedup |
|---|---|---|---|
| brain scoring, 492-word demo transcript | 143 ms | 2.6 ms | **54×** |
| brain scoring, 10,000-word transcript | 2,315 ms | 18 ms | **128×** |
| captions for 5 clips (batched, one call) | 2.0 ms | 2.9 ms | 0.7× |

Honest note: caption generation is tiny either way, so process spawn
dominates and Python is marginally faster for a handful of clips. The
Rust core earns its keep where compute is real — scoring long
transcripts. Whisper and the local LLM were already native
(faster-whisper / llama.cpp) and are unchanged.

## Options

```
--clips 5            how many clips to render
--ai auto            auto (local AI if model present, else brain) | localai | gemini | local
--size 9:16          9:16 (Shorts/Reels) | 1:1 | 16:9
--model base         whisper size: tiny/base/small/medium (bigger = slower, better)
--language hi        force language (auto-detect if unset; Hindi works)
--min-dur/--max-dur  clip length window in seconds (default 15–60)
--logo brand.png     brand overlay, top-right
--tighten            cut silences longer than 0.6 s
--framing fit        fit (default, small solid bars, side crop, no blur) | angles (smart camera) | crop (face-tracked) | pad (blurred bars)
--angle-pace normal  angles only: calm (5-9s/angle) | normal (3.5-7s) | fast (2.5-5s)
--fill 0.58          fit only: video height fraction of canvas 0.3-1.0 (0.32=whole frame/big bars, 1.0=full-bleed)
--bg-color black     fit-mode bar colour: name or #RRGGBB
--zoom 0.55          crop framing only: 0.55 wide | 0.8 mildly wide | 1.0 classic tight | 1.2 tighter
--no-captions        skip burned captions
--no-hook            skip hook text
--caption-style beast  caption look: curated name or any catalog style e.g. neon-anton-pop-07 (20,172 total)
--random-style       render with a random catalog style (name printed); alone: print a random style name
--list-styles        caption style count + curated list + catalog sample
--style-search WORD  search catalog, e.g. --style-search 'neon anton'
--library            list past projects and exit
--no-library         do not save this run to the project library
```

## How it works

1. **Transcribe** — faster-whisper (CPU, int8) with word-level timestamps.
2. **Score** — our local LLM (Qwen2.5-3B-Instruct GGUF via llama.cpp,
   temperature 0.2) reads the timestamped transcript and returns picks +
   hooks + scores as JSON; each score is averaged with the signal brain's
   score for the overlapping window. Without the model, every
   sentence-aligned 15–60 s window is scored by the brain alone on hook
   words/questions in the opening seconds (English + Hindi), emotional-word
   density, audio-energy peaks, speech pacing, and whether it ends on a
   complete sentence. Top non-overlapping windows win. (`--ai gemini`
   swaps the local LLM for Gemini; never required.)
3. **Framing** — default `fit`: source scaled so its height is `--fill`
   of the canvas (default 0.58: 1920×1080 → 1080×1114 centred in
   1080×1920, solid bars shrink from 656px to ~403px top/bottom, no
   blurred background; hook headline in the top bar, animated captions
   in the bottom bar). Honest tradeoff: smaller bars mean a symmetric
   side crop — at fill 0.58 about 55% of a 16:9 frame's width survives;
   `--fill 0.32` keeps the whole frame (608px tall, big bars) and
   `--fill 1.0` is full-bleed portrait. Geometry allows no option with
   small bars AND the whole wide frame.
   `--framing crop` is the face-tracked crop (faces sampled at 2 fps,
   multi-scale OpenCV YuNet, smoothed piecewise-linear crop; `--zoom` 0.55 wide …
   1.2 tighter); `--framing pad` gives blurred-bar framing.
   **`--framing angles` is the smart camera**: it switches angle by
   itself — FACE angle (tight full-bleed crop on the creator) while the
   narrator speaks with energy, SCENE angle (wide fit, solid bars) for
   gameplay/action and pauses — adal-badal every few seconds
   (`--angle-pace calm|normal|fast`), switching at sentence ends /
   speech gaps, never mid-word, with a 0.4 s glide transition between
   angles. Decisions come from transcript word timings (speech
   activity), audio energy (emphasis) and the YuNet face track (face
   presence; a static facecam box is locked from clustered
   detections so 1-second detection misses don't flicker the angle).
   Captions sit in the bottom bar on the SCENE angle and
   overlay the frame on the FACE angle; the hook follows the opening
   angle. No face found anywhere → the clip honestly stays on the
   SCENE angle the whole time, and any planned FACE segment with no
   actual face in it is converted to SCENE (no fake face angle, no
   gameplay crop at a remembered position).
4. **Captions** — ASS subtitles, current word highlighted, burned in.
   20,172 styles: 12 curated + a generated catalog (14 fonts incl.
   bundled OFL Anton/Bebas/Luckiest Guy/Poppins/Montserrat…, 16 colour
   themes, 5 animations — pop, karaoke-fill, fade, bounce, typewriter —
   18 border/size/position variants). Hook line drawn big for 3 seconds.
5. **Audio** — loudnorm to −14 LUFS so clips aren't quiet on mobile.

## Honest limits

- The local LLM is a 3B model — genuinely good at picking quotable,
  complete moments and writing hooks, but it is not Opus Clip's
  server-scale multimodal model: it judges the transcript, not faces or
  visuals, and scores are a ranking aid, not a promise. It needs ~3 GB
  free RAM and a few CPU minutes per video. Brain-only mode is instant
  and signal-based — good at loud, hooky moments, weaker on jokes.
- Face tracking is multi-scale YuNet (bundled ONNX, MIT) with Haar only
  as fallback, frames decoded via ffmpeg so AV1/VP9 downloads work.
  A face must agree across scales (or score very high at one) — tuned
  so gameplay textures don't invent faces while small/profile
  facecams are caught. Still not magic: a face turned fully away,
  occluded, or smaller than ~4.5% of frame width can be missed; then
  angles mode honestly stays SCENE for that stretch instead of
  faking a face angle, and crop mode falls back to centre crop.
- Whisper `base` is fast but imperfect; use `--model small` for accuracy
  if your machine can take it. CPU-only: a 3-minute video takes ~1–2
  minutes to transcribe on a modest laptop, plus render time.
- Needs spoken audio. Silent/B-roll-only video won't produce clips.

## Who made this

Built by **Abhishek**. Companion tool: [clipforge](https://github.com/lenevo02487/clipforge)
(the manual, zero-dependency clip cutter). clipmind is the automatic one.

Face cascade XML is from the OpenCV project (BSD-3-Clause); the YuNet
face model is from the OpenCV Zoo (MIT, see
`clipmind/assets/models/LICENSES.md`).

## License

MIT — use it for anything, including commercial work.
