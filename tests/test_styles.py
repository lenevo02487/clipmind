"""Caption style treasure: thousands of generated styles, all valid ASS."""
import os
import random
import unittest

from clipmind import captions
from clipmind.highlights import Word

WORDS = [Word("hello", 0.0, 0.4), Word("viral", 0.4, 0.8),
         Word("world", 0.8, 1.2), Word("again", 1.2, 1.6),
         Word("now", 1.6, 2.0)]


class TestCatalog(unittest.TestCase):
    def test_count_at_least_3000(self):
        self.assertGreaterEqual(len(captions.catalog()), 3000)
        self.assertGreaterEqual(captions.style_count(), 3000)
        # Exact: 14 fonts x 16 themes x 5 animations x 18 variants.
        self.assertEqual(len(captions.catalog()), 14 * 16 * 5 * 18)
        self.assertEqual(captions.style_count(),
                         len(captions.catalog()) + len(captions.STYLES))

    def test_names_deterministic_and_unique(self):
        names = captions.all_style_names()
        self.assertEqual(len(names), len(set(names)))
        self.assertIn("neon-anton-pop-07", captions.catalog())
        self.assertIn("beast", captions.STYLES)

    def test_bundled_fonts_present(self):
        fonts = os.listdir(captions.FONTS_DIR)
        for f in ("Anton-Regular.ttf", "BebasNeue-Regular.ttf",
                  "ArchivoBlack-Regular.ttf", "LuckiestGuy-Regular.ttf",
                  "Poppins-Bold.ttf", "Montserrat-ExtraBold.ttf"):
            self.assertIn(f, fonts)

    def test_sample_styles_render_valid_ass(self):
        rng = random.Random(42)
        sample = rng.sample(sorted(captions.catalog()), 60)
        # Plus one of every animation explicitly.
        sample += [f"neon-anton-{a}-07"
                   for a in captions.CATALOG_ANIMATIONS]
        for name in sample:
            ass = captions.build_ass(WORDS, 0.0, style=name)
            self.assertIn("[V4+ Styles]", ass, name)
            self.assertIn("Style: Clip,", ass, name)
            self.assertIn("Dialogue: 0,", ass, name)
            st = captions.get_style(name)
            self.assertIn(st.font, ass, name)

    def test_animations_distinct(self):
        outs = {}
        for anim in captions.CATALOG_ANIMATIONS:
            outs[anim] = captions.build_ass(
                WORDS, 0.0, style=f"classic-anton-{anim}-01")
        self.assertEqual(len(set(outs.values())),
                         len(captions.CATALOG_ANIMATIONS))
        self.assertIn(r"\fad(90,0)", outs["fade"])
        self.assertIn(r"\t(0,120,", outs["bounce"])
        # Typewriter first event shows only the first word.
        first = [ln for ln in outs["typewriter"].splitlines()
                 if ln.startswith("Dialogue")][0]
        self.assertIn("HELLO", first)
        self.assertNotIn("WORLD", first)
        # Karaoke fill: last event highlights every word.
        last = [ln for ln in outs["karaoke"].splitlines()
                if ln.startswith("Dialogue")][-1]
        self.assertEqual(last.count(r"\c&H"), 2 * len(WORDS))

    def test_search_and_random(self):
        hits = captions.search_styles("neon anton")
        self.assertTrue(hits)
        self.assertTrue(all("neon" in h and "anton" in h for h in hits))
        self.assertEqual(captions.search_styles("zzzznope"), [])
        name = captions.random_style(seed=7)
        self.assertIn(name, captions.all_style_names())
        self.assertEqual(name, captions.random_style(seed=7))

    def test_unknown_style_error(self):
        with self.assertRaises(ValueError):
            captions.get_style("no-such-style-xyz")
        with self.assertRaises(ValueError):
            captions.build_ass(WORDS, 0.0, style="no-such-style-xyz")

    def test_curated_styles_unchanged(self):
        # Curated 12 still exist and render (Rust parity tested elsewhere).
        self.assertEqual(len(captions.STYLES), 12)
        for name in captions.STYLES:
            ass = captions.build_ass(WORDS, 0.0, style=name)
            self.assertIn("Dialogue: 0,", ass, name)


if __name__ == "__main__":
    unittest.main()
