import json
import os
import tempfile
import unittest
from unittest import mock

from clipmind import captions, describe, library
from clipmind.highlights import Clip, Word


def make_clip():
    words = [Word("Nobody", 0.0, 0.4), Word("expected", 0.4, 0.8),
             Word("this", 0.8, 1.0), Word("secret.", 1.0, 1.5),
             Word("Watch", 1.6, 2.0), Word("till", 2.0, 2.3),
             Word("the", 2.3, 2.5), Word("end.", 2.5, 3.0)]
    return Clip(start=0.0, end=3.0, score=88.0, hook="NOBODY EXPECTED THIS",
                words=words, reasons=["test"])


class TestCaptionStyles(unittest.TestCase):
    def test_at_least_ten_styles(self):
        self.assertGreaterEqual(len(captions.STYLES), 10)
        for name in ("hormozi", "beast", "karaoke", "minimal", "neon",
                     "pop", "comic", "elegant", "bold-yellow",
                     "subtitle-classic", "default"):
            self.assertIn(name, captions.STYLES)

    def test_every_style_builds_ass(self):
        clip = make_clip()
        for name in captions.STYLES:
            ass = captions.build_ass(clip.words, 0.0, style=name)
            self.assertIn("[Events]", ass, name)
            self.assertIn("Dialogue:", ass, name)

    def test_styles_differ(self):
        clip = make_clip()
        default = captions.build_ass(clip.words, 0.0, style="default")
        beast = captions.build_ass(clip.words, 0.0, style="beast")
        minimal = captions.build_ass(clip.words, 0.0, style="minimal")
        self.assertNotEqual(default, beast)
        self.assertIn("NOBODY", default)       # uppercase
        self.assertIn("Nobody", minimal)       # sentence case kept

    def test_unknown_style_raises(self):
        with self.assertRaises(ValueError):
            captions.build_ass(make_clip().words, 0.0, style="nope")


class TestDescribe(unittest.TestCase):
    def test_template_has_hook_body_hashtags(self):
        desc = describe.template_description(make_clip())
        self.assertIn("Nobody Expected This", desc)
        self.assertIn("#shorts", desc)
        self.assertIn("Nobody expected this secret.", desc)

    def test_llm_mocked_and_fallback(self):
        clips = [make_clip()]
        fake = json.dumps(["AI description #shorts"])
        with mock.patch("clipmind.localai._generate", return_value=fake):
            descs = describe.make_descriptions(clips, use_llm=True)
        # Generic LLM hashtags are topped up with transcript keywords.
        self.assertTrue(descs[0].startswith("AI description #shorts"))
        self.assertIn("#secret", descs[0])
        with mock.patch("clipmind.localai._generate",
                        side_effect=RuntimeError("boom")):
            descs = describe.make_descriptions(clips, use_llm=True)
        self.assertIn("#shorts", descs[0])  # template fallback


class TestLibrary(unittest.TestCase):
    def test_save_and_list(self):
        clip = make_clip()
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, "clip01-score88.mp4")
            with open(fake, "wb") as f:
                f.write(b"not a real mp4")
            lib = os.path.join(td, "library")
            project = library.save_project(
                "/videos/My Long Video.mp4", [clip], [fake],
                ["desc #shorts\n"], caption_style="beast",
                ai_mode="localai", library_dir=lib)
            self.assertTrue(os.path.isdir(project))
            self.assertIn("my-long-video-", os.path.basename(project))
            with open(os.path.join(project, "metadata.json")) as f:
                meta = json.load(f)
            self.assertEqual(meta["caption_style"], "beast")
            self.assertEqual(meta["clips"][0]["score"], 88.0)
            self.assertEqual(meta["clips"][0]["hook"],
                             "NOBODY EXPECTED THIS")
            self.assertTrue(os.path.exists(
                os.path.join(project, "clip01-score88.txt")))
            projects = library.list_projects(lib)
            self.assertEqual(len(projects), 1)
            self.assertEqual(projects[0]["source"], "My Long Video.mp4")

    def test_empty_library(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(library.list_projects(td), [])


if __name__ == "__main__":
    unittest.main()
