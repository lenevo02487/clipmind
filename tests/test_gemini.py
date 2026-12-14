import json
import os
import unittest
from unittest import mock

from clipmind import gemini
from clipmind.highlights import Word


def make_words(n=200, wps=2.5):
    return [Word(f"word{i}.", i / wps, i / wps + 0.3) for i in range(n)]


class TestParsePicks(unittest.TestCase):
    def test_parse_and_snap(self):
        words = make_words()
        text = json.dumps([
            {"start": 10.2, "end": 40.0, "score": 88,
             "hook": "big secret revealed", "reason": "strong hook"},
            {"start": 50.0, "end": 75.0, "score": 70, "hook": "WOW MOMENT"},
        ])
        clips = gemini.parse_picks(text, words, top_n=5,
                                   min_dur=15, max_dur=60)
        self.assertEqual(len(clips), 2)
        self.assertEqual(clips[0].score, 88)
        self.assertEqual(clips[0].hook, "BIG SECRET REVEALED")
        self.assertTrue(clips[0].words)
        self.assertAlmostEqual(clips[0].start, clips[0].words[0].start)

    def test_overlap_and_clamp(self):
        words = make_words()
        text = json.dumps([
            {"start": 0, "end": 500, "score": 150, "hook": "A"},
            {"start": 5, "end": 30, "score": 90, "hook": "B"},
            {"start": "bad", "end": 10, "score": 10, "hook": "C"},
        ])
        clips = gemini.parse_picks(text, words, top_n=5,
                                   min_dur=15, max_dur=60)
        self.assertEqual(len(clips), 1)          # B overlaps A, C invalid
        self.assertLessEqual(clips[0].score, 100)
        self.assertLessEqual(clips[0].duration, 60.5)

    def test_markdown_fence(self):
        words = make_words()
        text = "```json\n" + json.dumps(
            [{"start": 0, "end": 30, "score": 55, "hook": "X"}]) + "\n```"
        clips = gemini.parse_picks(text, words, 5, 15, 60)
        self.assertEqual(len(clips), 1)


class TestAvailability(unittest.TestCase):
    def test_env_key(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(gemini.available())
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "x"}):
            self.assertTrue(gemini.available())

    def test_pick_clips_mocked(self):
        words = make_words()
        fake = json.dumps([{"start": 0, "end": 30, "score": 91,
                            "hook": "TEST HOOK", "reason": "mock"}])
        with mock.patch.dict(os.environ, {"GEMINI_API_KEY": "x"}), \
                mock.patch.object(gemini, "call_gemini",
                                  return_value=fake) as call:
            clips = gemini.pick_clips(words, top_n=3)
        self.assertEqual(len(clips), 1)
        self.assertEqual(clips[0].hook, "TEST HOOK")
        self.assertIn("word0", call.call_args[0][0])  # transcript in prompt


if __name__ == "__main__":
    unittest.main()
