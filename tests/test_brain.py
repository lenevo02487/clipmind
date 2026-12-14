import unittest

from clipmind.brain import extract_viral_clips

SEGS = [
    {"start": 0.0, "end": 5.0, "text": "Welcome to the show, normal intro talk here."},
    {"start": 5.0, "end": 10.0, "text": "Ruko! Ye sach koi nahi batata, paisa ka raaz suno!"},
    {"start": 10.0, "end": 16.0, "text": "Why do 9 out of 10 people fail? Galti yahi hoti hai."},
    {"start": 16.0, "end": 22.0, "text": "I was shocked and scared, we lost 40 lakh in a year."},
    {"start": 22.0, "end": 30.0, "text": "Then everything changed, revenue grew 300 percent, amazing!"},
    {"start": 30.0, "end": 40.0, "text": "Some flat routine discussion about office timings and meetings."},
    {"start": 40.0, "end": 50.0, "text": "क्यों डर सबसे बड़ा दुश्मन है? सच यही है, कभी मत रुको।"},
    {"start": 50.0, "end": 60.0, "text": "Thanks for watching, see you next time, bye everyone."},
]
ENERGY = [0.3] * 5 + [0.95] * 17 + [0.4] * 18 + [0.9] * 10 + [0.3] * 10


class TestBrain(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(extract_viral_clips([]), [])
        self.assertEqual(extract_viral_clips(None), [])

    def test_ranked_non_overlapping(self):
        clips = extract_viral_clips(SEGS, ENERGY, top_n=3,
                                    min_dur=15, max_dur=30)
        self.assertTrue(clips)
        self.assertLessEqual(len(clips), 3)
        scores = [c["score"] for c in clips]
        self.assertEqual(scores, sorted(scores, reverse=True))
        for c in clips:
            self.assertGreaterEqual(c["score"], 0)
            self.assertLessEqual(c["score"], 100)
            self.assertTrue(c["headline"])
            self.assertGreaterEqual(c["end"] - c["start"], 15)
            self.assertLessEqual(c["end"] - c["start"], 30)
        spans = sorted((c["start"], c["end"]) for c in clips)
        for (_, e1), (s2, _) in zip(spans, spans[1:]):
            self.assertLessEqual(e1, s2)

    def test_hooky_beats_flat(self):
        clips = extract_viral_clips(SEGS, ENERGY, top_n=1,
                                    min_dur=15, max_dur=30)
        self.assertLess(clips[0]["start"], 30)  # not the flat tail

    def test_no_energy_ok(self):
        clips = extract_viral_clips(SEGS, None, top_n=2,
                                    min_dur=15, max_dur=30)
        self.assertTrue(clips)


if __name__ == "__main__":
    unittest.main()
