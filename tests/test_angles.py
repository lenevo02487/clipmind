"""Smart camera-angle switching: FACE (speaking) <-> SCENE (gameplay)."""
import unittest

from clipmind import angles, render
from clipmind.highlights import Word


def words(spec):
    """spec: [(start, end, text)] clip-relative."""
    return [Word(t, a, b) for a, b, t in spec]


def talking(duration, sentence=4.0):
    """Continuous speech, a sentence every `sentence` seconds."""
    out, t = [], 0.0
    while t < duration:
        end = min(duration, t + sentence - 0.4)
        out.append(Word("word", t, end - 0.3))
        out.append(Word("done.", end - 0.3, end))
        t += sentence
    return out


def face_track(duration, found=True):
    return [(float(t), 0.5, 0.4, found) for t in range(int(duration) + 1)]


class TestPlanAngles(unittest.TestCase):
    def test_no_face_stays_scene(self):
        segs = angles.plan_angles(talking(30), [0.9] * 60,
                                  face_track(30, found=False), 30.0)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].angle, angles.SCENE)

    def test_talking_head_alternates(self):
        segs = angles.plan_angles(talking(30), [0.9] * 60,
                                  face_track(30), 30.0)
        self.assertGreaterEqual(len(segs), 4)
        self.assertEqual(segs[0].angle, angles.FACE)  # hook on face
        for a, b in zip(segs, segs[1:]):
            self.assertNotEqual(a.angle, b.angle)     # adal-badal
            self.assertAlmostEqual(a.end, b.start)
        self.assertAlmostEqual(segs[0].start, 0.0)
        self.assertAlmostEqual(segs[-1].end, 30.0)

    def test_segment_lengths_within_pace(self):
        for pace, (lo, hi) in angles.PACES.items():
            segs = angles.plan_angles(talking(40), [0.9] * 80,
                                      face_track(40), 40.0, pace=pace)
            for seg in segs[:-1]:
                self.assertGreaterEqual(seg.duration, lo - 0.01, pace)
                self.assertLessEqual(seg.duration, hi + 0.01, pace)

    def test_fast_switches_more_than_calm(self):
        fast = angles.plan_angles(talking(40), [0.9] * 80,
                                  face_track(40), 40.0, pace="fast")
        calm = angles.plan_angles(talking(40), [0.9] * 80,
                                  face_track(40), 40.0, pace="calm")
        self.assertGreater(len(fast), len(calm))

    def test_switches_snap_to_sentence_ends_never_mid_word(self):
        ws = talking(30, sentence=4.0)
        ends = {round(w.end, 3) for w in ws}
        segs = angles.plan_angles(ws, [0.9] * 60, face_track(30), 30.0)
        for seg in segs[:-1]:
            self.assertIn(round(seg.end, 3), ends)

    def test_pause_goes_scene_speech_goes_face(self):
        # Speak 0-10, silence 10-20, speak 20-30.
        ws = talking(10) + [Word(w.text, w.start + 20, w.end + 20)
                            for w in talking(10)]
        energy = [0.9] * 20 + [0.05] * 20 + [0.9] * 20
        segs = angles.plan_angles(ws, energy, face_track(30), 30.0)
        self.assertEqual(angles.angle_at(segs, 15.0), angles.SCENE)
        self.assertEqual(angles.angle_at(segs, 2.0), angles.FACE)

    def test_short_clip_single_angle(self):
        segs = angles.plan_angles(talking(3), [0.9] * 6,
                                  face_track(3), 3.0)
        self.assertEqual(len(segs), 1)
        self.assertEqual(segs[0].angle, angles.FACE)

    def test_bad_pace_raises(self):
        with self.assertRaises(ValueError):
            angles.plan_angles(talking(30), None, face_track(30), 30.0,
                               pace="turbo")


class TestMergeAss(unittest.TestCase):
    def test_captions_follow_angle(self):
        from clipmind.captions import build_ass
        ws = [Word("hello", 1.0, 1.5), Word("world", 8.0, 8.5)]
        bar = build_ass(ws, 0.0, 1080, 1920, margin_v_px=300,
                        alignment=2)
        overlay = build_ass(ws, 0.0, 1080, 1920)
        segs = [angles.AngleSegment(0.0, 5.0, angles.FACE),
                angles.AngleSegment(5.0, 12.0, angles.SCENE)]
        merged = render.merge_angle_ass(bar, overlay, segs)
        self.assertIn("Style: ClipFace,", merged)
        events = [ln for ln in merged.splitlines()
                  if ln.startswith("Dialogue:")]
        self.assertEqual(len(events), 2)
        self.assertIn(",ClipFace,", events[0])   # face angle: overlay
        self.assertIn(",Clip,", events[1])       # scene angle: bar


if __name__ == "__main__":
    unittest.main()
