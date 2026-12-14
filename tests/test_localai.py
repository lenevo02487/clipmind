import json
import os
import unittest
from unittest import mock

from clipmind import localai
from clipmind.highlights import Clip, Word


def make_words(n=200, wps=2.5):
    return [Word(f"word{i}.", i / wps, i / wps + 0.3) for i in range(n)]


class TestAvailability(unittest.TestCase):
    def test_needs_engine_and_model(self):
        with mock.patch.object(localai, "_llama_available",
                               return_value=False), \
                mock.patch.object(localai, "find_model",
                                  return_value="/x/model.gguf"):
            self.assertFalse(localai.available())
        with mock.patch.object(localai, "_llama_available",
                               return_value=True), \
                mock.patch.object(localai, "find_model",
                                  return_value=None):
            self.assertFalse(localai.available())
        with mock.patch.object(localai, "_llama_available",
                               return_value=True), \
                mock.patch.object(localai, "find_model",
                                  return_value="/x/model.gguf"):
            self.assertTrue(localai.available())

    def test_find_model_env(self):
        with mock.patch.dict(os.environ,
                             {"CLIPMIND_MODEL": __file__}):
            self.assertEqual(localai.find_model(), __file__)


class TestPickClipsMocked(unittest.TestCase):
    def test_parse_snap_and_label(self):
        words = make_words()
        fake = json.dumps([
            {"start": 10.2, "end": 40.0, "score": 88,
             "hook": "big secret revealed", "reason": "strong hook"},
            {"start": 50.0, "end": 75.0, "score": 70, "hook": "WOW"},
        ])
        with mock.patch.object(localai, "_generate",
                               return_value=fake) as gen:
            clips = localai.pick_clips(words, top_n=5)
        self.assertEqual(len(clips), 2)
        self.assertEqual(clips[0].hook, "BIG SECRET REVEALED")
        self.assertTrue(clips[0].reasons[0].startswith("local-ai"))
        self.assertIn("word0", gen.call_args[0][0])  # transcript in prompt
        self.assertIsNotNone(localai.LAST_INFERENCE_SECONDS)

    def test_markdown_fence_and_garbage(self):
        words = make_words()
        fake = "```json\n" + json.dumps(
            [{"start": 0, "end": 30, "score": 55, "hook": "X"},
             {"start": "bad", "end": 10, "score": 1}]) + "\n```"
        with mock.patch.object(localai, "_generate", return_value=fake):
            clips = localai.pick_clips(words, top_n=5)
        self.assertEqual(len(clips), 1)

    def test_no_usable_clips_raises(self):
        words = make_words()
        with mock.patch.object(localai, "_generate", return_value="[]"):
            with self.assertRaises(ValueError):
                localai.pick_clips(words, top_n=5)

    def test_blend_with_brain_score(self):
        words = make_words()
        fake = json.dumps([{"start": 10, "end": 40, "score": 80,
                            "hook": "HOOK", "reason": "r"}])
        brain = [Clip(start=12, end=38, score=60.0, hook="B")]
        with mock.patch.object(localai, "_generate", return_value=fake):
            clips = localai.pick_clips(words, top_n=5, brain_clips=brain)
        self.assertEqual(clips[0].score, 70.0)  # avg(80, 60)
        self.assertIn("brain 60", clips[0].reasons[-1])

    def test_no_brain_overlap_keeps_ai_score(self):
        words = make_words()
        fake = json.dumps([{"start": 10, "end": 40, "score": 80,
                            "hook": "HOOK"}])
        brain = [Clip(start=60, end=79, score=60.0, hook="B")]
        with mock.patch.object(localai, "_generate", return_value=fake):
            clips = localai.pick_clips(words, top_n=5, brain_clips=brain)
        self.assertEqual(clips[0].score, 80.0)


if __name__ == "__main__":
    unittest.main()
