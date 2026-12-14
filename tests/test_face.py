"""Face detection fix: YuNet multi-scale, facecam box, honest fallback."""
import os
import unittest

from clipmind import angles, reframe
from clipmind.highlights import Word
from clipmind.reframe import FaceSample

DEMO = "/tmp/clipforge-demo/source.mp4"


def sample(t, found, x=0.18, y=0.66, w=0.15, h=0.36):
    box = (x - w / 2, y - h / 2, w, h) if found else None
    return FaceSample(t, x, y, found, box=box,
                      score=0.92 if found else 0.0,
                      source="yunet" if found else "none",
                      detected=found)


class TestFacecamBox(unittest.TestCase):
    def test_static_overlay_cluster_locks_box(self):
        samples = [sample(t / 2, True) for t in range(12)]
        box = reframe.facecam_box(samples)
        self.assertIsNotNone(box)
        self.assertLess(box[0], 0.18)
        self.assertGreater(box[0] + box[2], 0.18)

    def test_roaming_faces_no_box(self):
        samples = [sample(t / 2, True, x=0.1 + 0.07 * t)
                   for t in range(12)]
        self.assertIsNone(reframe.facecam_box(samples))

    def test_huge_talking_head_no_box(self):
        samples = [sample(t / 2, True, x=0.5, y=0.45, w=0.45, h=0.6)
                   for t in range(12)]
        self.assertIsNone(reframe.facecam_box(samples))

    def test_short_gap_filled_long_absence_not(self):
        # Detected 0-2s, miss at 2.5 (gap 1.0s), detected 3s,
        # then facecam gone 3.5-8s, back at 8.5s.
        samples = []
        t = 0.0
        while t <= 9.0:
            found = t <= 2.0 or t == 3.0 or t >= 8.5
            samples.append(sample(t, found))
            t += 0.5
        filled = reframe._fill_facecam_gaps(samples)
        by_t = {s.t: s for s in filled}
        self.assertTrue(by_t[2.5].found)
        self.assertEqual(by_t[2.5].source, "facecam")
        self.assertFalse(by_t[2.5].detected)
        for t in (4.0, 5.0, 6.0, 7.0, 8.0):
            self.assertFalse(by_t[t].found, t)  # truly absent stays absent


class TestHonestFallback(unittest.TestCase):
    def talking(self, duration=30.0):
        out, t = [], 0.0
        while t < duration:
            end = min(duration, t + 3.6)
            out.append(Word("word", t, end - 0.3))
            out.append(Word("done.", end - 0.3, end))
            t += 4.0
        return out

    def test_face_segment_without_face_becomes_scene(self):
        # Face only in the first 3 seconds; speech/energy throughout.
        track = [(t / 2, 0.18, 0.66, t / 2 <= 3.0) for t in range(61)]
        segs = angles.plan_angles(self.talking(), [0.9] * 60,
                                  track, 30.0)
        found = [t for t, _x, _y, f in track if f]
        for seg in segs:
            if seg.angle == angles.FACE:
                self.assertTrue(
                    any(seg.start - 0.25 <= t < seg.end for t in found),
                    f"fake FACE segment {seg}")
        self.assertEqual(angles.angle_at(segs, 18.0), angles.SCENE)
        self.assertEqual(angles.angle_at(segs, 25.0), angles.SCENE)

    def test_validate_direct(self):
        segs = [angles.AngleSegment(0, 5, angles.SCENE),
                angles.AngleSegment(5, 10, angles.FACE),
                angles.AngleSegment(10, 15, angles.SCENE)]
        track = [(1.0, 0.5, 0.4, True)]
        out = angles._validate(segs, track)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].angle, angles.SCENE)


class TestYuNetModel(unittest.TestCase):
    def test_model_bundled(self):
        self.assertTrue(os.path.exists(reframe._YUNET))
        self.assertGreater(os.path.getsize(reframe._YUNET), 100_000)

    @unittest.skipUnless(os.path.exists(DEMO), "demo source absent")
    def test_demo_facecam_frames_detect_gameplay_does_not(self):
        # Clip01 source window 12.96-41.02: creator facecam is on
        # screen ~19-23s and ~37.5-40.5s, absent ~25-28s (the old
        # broken t18 stretch was full gameplay).
        face = reframe.face_track_detailed(DEMO, 19.0, 23.0)
        self.assertGreaterEqual(
            sum(s.detected for s in face), len(face) - 1, face)
        gone = reframe.face_track_detailed(DEMO, 25.0, 28.0)
        self.assertEqual(sum(s.found for s in gone), 0, gone)


if __name__ == "__main__":
    unittest.main()


class TestValidateSplitsAbsence(unittest.TestCase):
    def test_long_absence_inside_face_segment_cut_to_scene(self):
        # Face 16.5-17.0 and 20.0-21.5 inside a planned 16.7-22 FACE
        # segment (the old demo t18 gameplay-in-face-angle bug).
        track = [(t / 2, 0.18, 0.66, t / 2 in (16.5, 17.0, 20.0, 20.5,
                                                21.0, 21.5))
                 for t in range(61)]
        segs = [angles.AngleSegment(0, 16.7, angles.SCENE),
                angles.AngleSegment(16.7, 22.0, angles.FACE),
                angles.AngleSegment(22.0, 28.0, angles.SCENE)]
        out = angles._validate(segs, track)
        self.assertEqual(angles.angle_at(out, 18.5), angles.SCENE)
        self.assertEqual(angles.angle_at(out, 20.5), angles.FACE)
