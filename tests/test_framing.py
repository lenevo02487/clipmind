"""Fit framing: small solid bars via --fill, symmetric side crop, no blur.
fill~0.32 keeps the whole 16:9 frame; default 0.58 shrinks the bars."""
import os
import subprocess
import tempfile
import unittest

from clipmind import captions, reframe, render
from clipmind.highlights import Clip, Word


class TestFitLayout(unittest.TestCase):
    def test_16x9_into_9x16_full_width(self):
        fg_w, fg_h, pad_x, pad_y = reframe.fit_layout(1920, 1080,
                                                      1080, 1920)
        self.assertEqual((fg_w, fg_h), (1080, 608))
        self.assertEqual(pad_x, 0)
        self.assertEqual(pad_y, (1920 - 608) // 2)

    def test_aspect_preserved_no_crop(self):
        for src in [(1920, 1080), (1280, 720), (1080, 1080),
                    (720, 1280), (640, 480)]:
            fg_w, fg_h, pad_x, pad_y = reframe.fit_layout(
                src[0], src[1], 1080, 1920)
            self.assertAlmostEqual(fg_w / fg_h, src[0] / src[1],
                                   delta=0.01, msg=str(src))
            self.assertLessEqual(fg_w, 1080)
            self.assertLessEqual(fg_h, 1920)
            # Touches at least one pair of canvas edges: nothing shrunk
            # beyond the fit, nothing cropped.
            self.assertTrue(fg_w == 1080 or fg_h == 1920, str(src))

    def test_fill_layout_default_smaller_bars(self):
        fg_w, fg_h, pad_x, pad_y, crop_w, crop_h = reframe.fill_layout(
            1920, 1080, 1080, 1920)  # default fill 0.58
        self.assertEqual((fg_w, fg_h), (1080, 1114))
        self.assertEqual(pad_y, (1920 - 1114) // 2)   # 403, was 656
        self.assertLess(pad_y, 656)
        self.assertEqual(crop_h, 1080)
        # Honest math: ~55% of source width survives at fill 0.58.
        self.assertAlmostEqual(crop_w / 1920, 0.545, delta=0.01)

    def test_fill_layout_whole_frame_and_full_bleed(self):
        # fill ~0.32: whole frame, big bars, no crop.
        fg_w, fg_h, _px, pad_y, crop_w, _ch = reframe.fill_layout(
            1920, 1080, 1080, 1920, fill=0.3167)
        self.assertEqual(crop_w, 1920)
        self.assertEqual((fg_w, fg_h), (1080, 608))
        self.assertEqual(pad_y, 656)
        # fill 1.0: full-bleed portrait, no bars.
        fg_w, fg_h, _px, pad_y, crop_w, _ch = reframe.fill_layout(
            1920, 1080, 1080, 1920, fill=1.0)
        self.assertEqual((fg_w, fg_h, pad_y), (1080, 1920, 0))
        self.assertEqual(crop_w, 608)
        with self.assertRaises(ValueError):
            reframe.fill_layout(1920, 1080, 1080, 1920, fill=0.2)
        with self.assertRaises(ValueError):
            reframe.fill_layout(1920, 1080, 1080, 1920, fill=1.5)

    def test_fit_filter_default_and_whole_frame(self):
        f = render.fit_filter("[0:v]", 1920, 1080, 1080, 1920)
        self.assertIn("crop=1046:1080", f)
        self.assertIn("scale=1080:1114", f)
        self.assertIn("pad=1080:1920:0:403:color=black", f)
        self.assertNotIn("gblur", f)
        f = render.fit_filter("[0:v]", 1920, 1080, 1080, 1920,
                              fill=0.3167)
        self.assertIn("scale=1080:608", f)
        self.assertIn("pad=1080:1920:0:656:color=black", f)
        self.assertNotIn("crop", f)
        self.assertNotIn("gblur", f)

    def test_bg_color(self):
        self.assertEqual(render.sanitize_bg_color("#112233"), "0x112233")
        self.assertEqual(render.sanitize_bg_color("White"), "white")
        with self.assertRaises(ValueError):
            render.sanitize_bg_color("black;evil")

    def test_caption_margin_in_bottom_bar(self):
        margin = render.fit_caption_margin(1920, 1080, 1080, 1920)
        # Video bottom edge at y=1264; caption bottom at 1920-margin
        # must sit below it, inside the 656px bottom bar.
        self.assertLess(1920 - margin, 1920)
        self.assertGreater(1920 - margin, 1264)
        words = [Word("hello", 0.0, 0.5), Word("world", 0.5, 1.0)]
        ass = captions.build_ass(words, 0.0, margin_v_px=margin,
                                 alignment=2)
        self.assertIn(f",2,60,60,{margin},1", ass)


class TestFitRenderPixels(unittest.TestCase):
    """Render a synthetic red|blue frame: both edge colours must survive
    at full width (zero crop), bars solid black (no blur)."""

    def test_full_frame_visible_solid_bars(self):
        with tempfile.TemporaryDirectory() as td:
            src = os.path.join(td, "src.mp4")
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error",
                 "-f", "lavfi", "-i", "color=red:size=320x180:rate=10",
                 "-f", "lavfi", "-i", "color=blue:size=320x180:rate=10",
                 "-f", "lavfi", "-i", "sine=frequency=440",
                 "-filter_complex",
                 "[0:v][1:v]hstack,scale=640:180[v]",
                 "-map", "[v]", "-map", "2:a", "-t", "2",
                 "-c:v", "libx264", "-pix_fmt", "yuv420p",
                 "-c:a", "aac", src], check=True)
            clip = Clip(start=0.0, end=2.0, score=90.0,
                        hook="POORA VIDEO",
                        words=[Word("poora", 0.1, 0.6),
                               Word("video", 0.6, 1.1)])
            out = os.path.join(td, "out.mp4")
            render.render_clip(src, clip, out, framing="fit",
                               src_w=640, src_h=180)
            raw = subprocess.run(
                ["ffmpeg", "-v", "error", "-ss", "1", "-i", out,
                 "-frames:v", "1", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-"],
                check=True, capture_output=True).stdout
            self.assertEqual(len(raw), 1080 * 1920 * 3)

            class Img:
                size = (1080, 1920)

                @staticmethod
                def getpixel(xy):
                    x, y = xy
                    i = (y * 1080 + x) * 3
                    return tuple(raw[i:i + 3])

            img = Img()
            fg_w, fg_h, _px, pad_y = reframe.fit_layout(
                640, 180, 1080, 1920)
            mid_y = pad_y + fg_h // 2
            # Extreme left edge red, extreme right edge blue: full width.
            r, g, b = img.getpixel((4, mid_y))
            self.assertGreater(r, 150)
            self.assertLess(b, 100)
            r, g, b = img.getpixel((1075, mid_y))
            self.assertGreater(b, 150)
            self.assertLess(r, 100)
            # Solid black bars (corner pixels away from hook text).
            for xy in [(4, 4), (1075, 4), (4, 1915), (1075, 1915)]:
                self.assertLess(max(img.getpixel(xy)), 25, str(xy))


if __name__ == "__main__":
    unittest.main()
