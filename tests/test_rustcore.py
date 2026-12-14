"""Rust core parity: same input -> same ranked clips / ASS / hooks.

Skipped when the binary is not built; the Python fallback is covered by
the rest of the suite (and by CLIPMIND_NO_RUST=1 runs).
"""
import os
import unittest

from clipmind import brain, captions, rustcore
from clipmind.highlights import Word, find_highlights, sanitize_hook
from tests.test_brain import ENERGY, SEGS


def W(text):
    return [Word(t, i * 0.4, i * 0.4 + 0.35)
            for i, t in enumerate(text.split())]


@unittest.skipUnless(rustcore.available(), "clipmind-core not built")
class TestRustParity(unittest.TestCase):
    def test_score_parity(self):
        py = brain.extract_viral_clips(SEGS, ENERGY, top_n=3,
                                       min_dur=15, max_dur=30)
        rust = rustcore.run({"op": "score", "segments": SEGS,
                             "energy": ENERGY, "hop": 1.0, "top_n": 3,
                             "min_dur": 15, "max_dur": 30})
        self.assertIsNotNone(rust)
        self.assertEqual(len(py), len(rust["clips"]))
        for p, r in zip(py, rust["clips"]):
            self.assertEqual(p["start"], r["start"])
            self.assertEqual(p["end"], r["end"])
            self.assertAlmostEqual(p["score"], r["score"], delta=0.2)
            self.assertEqual(p["headline"], r["headline"])
            self.assertEqual(p["reasons"], r["reasons"])

    def test_find_highlights_same_both_ways(self):
        text = " ".join(
            f"Sentence number {i} has a secret nobody expected here."
            for i in range(40))
        words = W(text)
        with_rust = find_highlights(words, energy=[0.8] * 200, top_n=3,
                                    min_dur=15, max_dur=40)
        os.environ["CLIPMIND_NO_RUST"] = "1"
        try:
            without = find_highlights(words, energy=[0.8] * 200, top_n=3,
                                      min_dur=15, max_dur=40)
        finally:
            del os.environ["CLIPMIND_NO_RUST"]
        self.assertEqual(
            [(round(c.start, 3), round(c.end, 3), c.hook)
             for c in with_rust],
            [(round(c.start, 3), round(c.end, 3), c.hook)
             for c in without])
        for a, b in zip(with_rust, without):
            self.assertAlmostEqual(a.score, b.score, delta=0.2)

    def test_captions_byte_identical_all_styles(self):
        words = W("Nobody expected this secret. Watch till the end now")
        os.environ["CLIPMIND_NO_RUST"] = "1"
        try:
            py = {name: captions.build_ass(words, 0.0, style=name)
                  for name in captions.STYLES}
        finally:
            del os.environ["CLIPMIND_NO_RUST"]
        for name in captions.STYLES:
            self.assertEqual(captions.build_ass(words, 0.0, style=name),
                             py[name], name)

    def test_sanitize_hook_parity(self):
        words = W("Surprise! The diamond band was hidden under the old "
                  "server room floor and nobody expected this at all.")
        for hook in ("SURPRISE DIABAND", "WHAT", "NOBODY EXPECTED THIS",
                     "SURPRISE THE HIDDEN XYZABC", ""):
            rust = rustcore.run({"op": "sanitize_hook", "hook": hook,
                                 "words": [w.__dict__ for w in words]})
            self.assertIsNotNone(rust)
            os.environ["CLIPMIND_NO_RUST"] = "1"
            try:
                py = sanitize_hook(hook, words)
            finally:
                del os.environ["CLIPMIND_NO_RUST"]
            self.assertEqual(rust["hook"], py, hook)


if __name__ == "__main__":
    unittest.main()
