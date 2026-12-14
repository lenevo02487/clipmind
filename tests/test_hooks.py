import unittest

from clipmind import describe
from clipmind.brain import extract_viral_clips
from clipmind.gemini import parse_picks
from clipmind.highlights import Clip, Word, make_hook, sanitize_hook


def W(text):
    return [Word(t, i * 0.4, i * 0.4 + 0.35)
            for i, t in enumerate(text.split())]


WORDS = W("Surprise! The diamond band was hidden under the old server "
          "room floor and nobody expected this at all.")


class TestSanitizeHook(unittest.TestCase):
    def test_gibberish_rebuilt(self):
        hook = sanitize_hook("SURPRISE DIABAND", WORDS)
        self.assertNotIn("DIABAND", hook)
        self.assertGreaterEqual(len(hook.split()), 3)

    def test_single_word_rebuilt(self):
        hook = sanitize_hook("WHAT", WORDS)
        self.assertGreaterEqual(len(hook.split()), 3)

    def test_good_hook_kept(self):
        self.assertEqual(sanitize_hook("NOBODY EXPECTED THIS", WORDS),
                         "NOBODY EXPECTED THIS")
        self.assertEqual(sanitize_hook("THE HIDDEN DIAMOND BAND", WORDS),
                         "THE HIDDEN DIAMOND BAND")

    def test_one_stray_word_dropped(self):
        self.assertEqual(sanitize_hook("SURPRISE THE HIDDEN XYZABC", WORDS),
                         "SURPRISE THE HIDDEN")

    def test_empty_hook_rebuilt(self):
        self.assertGreaterEqual(len(sanitize_hook("", WORDS).split()), 3)

    def test_parse_picks_sanitizes(self):
        words = W(" ".join(f"word{i}" for i in range(80)))
        text = ('[{"start": 0, "end": 20, "score": 90, '
                '"hook": "SURPRISE DIABAND", "reason": "x"}]')
        clips = parse_picks(text, words, 1, 15, 60)
        self.assertNotIn("DIABAND", clips[0].hook)

    def test_make_hook_min_words(self):
        hook = make_hook(W("What? Nobody expected this secret ending."))
        self.assertGreaterEqual(len(hook.split()), 3)

    def test_brain_headline_min_words(self):
        segs = [
            {"start": 0.0, "end": 1.0, "text": "What?"},
            {"start": 1.0, "end": 8.0,
             "text": "Nobody expected this secret to change everything!"},
            {"start": 8.0, "end": 16.0,
             "text": "We lost 40 lakh and everyone was shocked and scared."},
            {"start": 16.0, "end": 24.0,
             "text": "Then revenue grew 300 percent, amazing truth!"},
        ]
        clips = extract_viral_clips(segs, [0.9] * 24, top_n=1,
                                    min_dur=15, max_dur=30)
        self.assertGreaterEqual(len(clips[0]["headline"].split()), 3)


class TestKeywordHashtags(unittest.TestCase):
    def test_keywords_not_generic(self):
        clip = Clip(0, 10, 85, "NOBODY EXPECTED THIS", WORDS)
        desc = describe.template_description(clip)
        self.assertIn("#diamond", desc)
        self.assertIn("#hidden", desc)
        self.assertIn("#shorts", desc)
        self.assertNotIn("#trending", desc)
        self.assertNotIn("#clipmind", desc)


if __name__ == "__main__":
    unittest.main()
