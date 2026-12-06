import math
import unittest

import numpy as np

from inertia.racing_line.track import EDGE_MARGIN_M, _close_headings, build_track


def circle(radius=12.0):
    length = math.tau * radius
    samples = [(float(s), 1 / radius, 2.0 + 0.4 * math.cos(s / radius)) for s in np.arange(0, length, 0.2)]
    return length, samples


class TrackTest(unittest.TestCase):
    def test_steering_heading_closes_loop_when_vision_underestimates_turning(self):
        length, samples = circle()
        flattened = [(s, 0.0, width) for s, _, width in samples]
        steering = [(s, k * 1.25) for s, k, _ in samples]
        track = build_track(length, flattened, steering)
        self.assertIsNotNone(track)
        assert track is not None
        self.assertAlmostEqual(float(track.curvature.sum() * track.step), math.tau, places=6)
        self.assertGreater(np.ptp(np.linalg.norm(track.left - track.right, axis=1)), 0.7)

    def test_fit_distributes_position_error_while_preserving_segment_lengths(self):
        angle = np.arange(120) * math.tau / 120
        biased = angle + 0.4 * np.sin(angle)
        closed = _close_headings(biased)
        self.assertIsNotNone(closed)
        assert closed is not None
        self.assertAlmostEqual(float(np.cos(closed).mean()), 0.0, places=6)
        self.assertAlmostEqual(float(np.sin(closed).mean()), 0.0, places=6)
        self.assertLess(float(np.max(np.abs(closed - biased))), 0.55)

    def test_closes_both_edges_and_optimizes_within_variable_width(self):
        length, samples = circle()
        track = build_track(length, samples)
        self.assertIsNotNone(track)
        assert track is not None
        self.assertAlmostEqual(track.length, length)
        for points in (track.centre, track.left, track.right, track.line):
            self.assertLess(np.linalg.norm(points[0] - points[-1]), 0.7)
        width = np.linalg.norm(track.left - track.right, axis=1)
        self.assertGreater(np.ptp(width), 0.7)
        for edge in (track.left, track.right):
            self.assertGreaterEqual(np.min(np.linalg.norm(edge - track.line, axis=1)), EDGE_MARGIN_M - 1e-8)
        self.assertGreater(np.max(np.linalg.norm(track.line - track.centre, axis=1)), 0.35)
        self.assertTrue(np.all(np.isfinite(track.speed_squared)))

    def test_rejects_large_unobserved_gap_and_non_loop(self):
        length, samples = circle()
        visible = [sample for sample in samples if sample[0] > 8.0]
        self.assertIsNone(build_track(length, visible))
        self.assertIsNone(build_track(length, [(station, 0.0, width) for station, _, width in samples]))

    def test_odometry_can_close_an_occlusion_but_does_not_mark_it_observed(self):
        length, samples = circle()
        clear = [sample for sample in samples if not 22 < sample[0] < 35]
        track = build_track(length, clear, [(s, k) for s, k, _ in samples])
        self.assertIsNotNone(track)
        assert track is not None
        self.assertFalse(bool(track.observed[track.indices(np.array(30.0))]))
        self.assertTrue(bool(track.observed[track.indices(np.array(15.0))]))
