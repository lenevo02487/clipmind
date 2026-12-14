import unittest

from clipmind.highlights import (Word, find_highlights, make_hook,
                                 score_window, split_sentences)
from clipmind.captions import build_ass, group_lines
from clipmind.render import keep_segments, remap_time
from clipmind.reframe import crop_x_expression, smooth


def words_from(text, start=0.0, wps=2.5):
    out, t = [], start
    for tok in text.split():
        out.append(Word(tok, t, t + 1 / wps))
        t += 1 / wps
    return out


class TestSentences(unittest.TestCase):
    def test_split_on_punctuation(self):
        s = split_sentences(words_from("Hello there. How are you? Fine!"))
        self.assertEqual(len(s), 3)

    def test_split_on_long_pause(self):
        w = words_from("hello world") + words_from("again now", start=10.0)
        self.assertEqual(len(split_sentences(w)), 2)


class TestScoring(unittest.TestCase):
    def test_hook_beats_flat(self):
        hooky = words_from(
            "Why does nobody tell you this secret? It is crazy and "
            "shocking! I made 5000 dollars with this one mistake fix. "
            "Wait, look at this insane truth right now please today.")
        flat = words_from(
            "The table is near the window in the room. A chair sits "
            "beside it on the floor. The wall is painted a light color. "
            "There is a door on the other side of the room over there.")
        hs, _ = score_window(hooky, [0.9] * 40, 0.5, [])
        fs, _ = score_window(flat, [0.2] * 40, 0.5, [])
        self.assertGreater(hs, fs)
        self.assertTrue(0 <= fs <= 100 and 0 <= hs <= 100)

    def test_empty_window(self):
        self.assertEqual(score_window([], [], 0.5, []), (0.0, []))


class TestFindHighlights(unittest.TestCase):
    def test_non_overlapping_top_n(self):
        text = " ".join(
            f"Sentence number {i} has some interesting words inside it."
            for i in range(40))
        clips = find_highlights(words_from(text), top_n=3,
                                min_dur=15, max_dur=40)
        self.assertEqual(len(clips), 3)
        for a in clips:
            self.assertTrue(15 <= a.duration <= 40.5)
            for b in clips:
                if a is not b:
                    self.assertTrue(a.end <= b.start or b.end <= a.start)

    def test_make_hook(self):
        hook = make_hook(words_from("this secret changed everything. more"))
        self.assertIn("SECRET", hook)
        self.assertLessEqual(len(hook), 60)


class TestCaptions(unittest.TestCase):
    def test_ass_highlight_and_relative_time(self):
        w = words_from("hello brave new world", start=100.0)
        ass = build_ass(w, clip_start=100.0)
        self.assertIn(r"\c&H00FFFF&", ass)
        self.assertIn("0:00:00.00", ass)
        self.assertIn("HELLO", ass)

    def test_group_lines_gap(self):
        w = words_from("one two") + words_from("three", start=20.0)
        self.assertEqual(len(group_lines(w)), 2)


class TestTighten(unittest.TestCase):
    def test_keep_and_remap(self):
        keeps = keep_segments(0.0, 30.0, [(10.0, 14.0)], pad=0.0)
        self.assertEqual(keeps, [(0.0, 10.0), (14.0, 30.0)])
        self.assertAlmostEqual(remap_time(20.0, keeps, 0.0), 16.0)
        self.assertAlmostEqual(remap_time(5.0, keeps, 0.0), 5.0)


class TestReframe(unittest.TestCase):
    def test_center_when_no_face(self):
        # Default zoom 0.55: crop window ~58% of source width (wide,
        # scene visible), centred when no face is tracked.
        from clipmind.reframe import crop_geometry
        crop_w, _ = crop_geometry(1920, 1080, 1080, 1920)
        self.assertGreaterEqual(crop_w / 1920, 0.55)
        self.assertLessEqual(crop_w / 1920, 0.65)
        expr = crop_x_expression([], 1920, 1080, 1080, 1920)
        self.assertEqual(expr, str(int(0.5 * 1920 - crop_w / 2)))
        # Classic tight crop still available at zoom=1.0.
        tight_w, _ = crop_geometry(1920, 1080, 1080, 1920, zoom=1.0)
        self.assertEqual(tight_w, 608)
        tighter_w, _ = crop_geometry(1920, 1080, 1080, 1920, zoom=1.2)
        self.assertLess(tighter_w, tight_w)

    def test_expression_clamped(self):
        expr = crop_x_expression([(0.0, 0.0), (5.0, 1.0), (10.0, 0.5)],
                                 1920, 1080, 1080, 1920)
        self.assertIn("if(lt(t,", expr)

    def test_smooth(self):
        pts = smooth([(0, 0.0), (1, 1.0), (2, 0.0), (3, 1.0)])
        self.assertTrue(all(0 <= x <= 1 for _, x in pts))


if __name__ == "__main__":
    unittest.main()
