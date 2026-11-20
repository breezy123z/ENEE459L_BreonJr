"""Test Lab 12 formulas, validation, and capture timing semantics."""
import math
import unittest
import clock_model as cm
import skew_calib as sc

class Lab12Tests(unittest.TestCase):
    def test_floor(self):
        r = cm.quantisation_floor(100, 100/3)
        self.assertAlmostEqual(r['worst_case_ms'], 200/3)
        self.assertAlmostEqual(r['rms_ms'], math.sqrt((100**2 + (100/3)**2)/12))
        self.assertEqual(r['dominant'], 'hop')
        self.assertAlmostEqual(r['dominant_share'], .9)
        self.assertEqual(cm.quantisation_floor(10, 10)['dominant'], 'hop')
        self.assertEqual(cm.quantisation_floor(1, 2)['dominant'], 'frame')

    def test_floor_invalid(self):
        for args in [(0, 1), (1, -1), (True, 1), (float('nan'), 1), (1, float('inf'))]:
            with self.subTest(args=args), self.assertRaises(cm.ClockError): cm.quantisation_floor(*args)

    def test_stamps(self):
        r = cm.stamp_triple(1, 1.25, 1.5)
        self.assertEqual((r['to_available_ms'], r['to_decided_ms'], r['total_ms']), (250, 250, 500))
        self.assertEqual(cm.stamp_triple(0, 0, 0)['total_ms'], 0)
        for args in [(2, 1, 3), (1, 3, 2), (-1, 0, 1), (0, float('nan'), 1)]:
            with self.subTest(args=args), self.assertRaises(cm.ClockError): cm.stamp_triple(*args)

    def test_clock(self):
        self.assertAlmostEqual(cm.clock_agreement_ms([1, -2], [1.002, -2.001]), 2)
        for a, b in [([], []), ([1], []), ([1, 2], [1]), ([float('inf')], [1]), ([True], [1])]:
            with self.subTest(a=a, b=b), self.assertRaises(cm.ClockError): cm.clock_agreement_ms(a, b)

    def test_window(self):
        r = sc.window_covers_residual(.1, 100)
        self.assertFalse(r['covers'])
        self.assertFalse(r['comfortable'])
        self.assertTrue(sc.window_covers_residual(.2, 100)['comfortable'])
        for w, r in [(0, 1), (1, 0), (1, -1), (float('nan'), 1)]:
            with self.subTest(w=w, r=r), self.assertRaises(sc.SkewError): sc.window_covers_residual(w, r)

    def test_coverage_regions(self):
        self.assertEqual(sc.coverage(0, 4, 10), 0)
        self.assertAlmostEqual(sc.coverage(3, 4, 10), .6)
        self.assertAlmostEqual(sc.coverage(5, 4, 10), .9)
        self.assertEqual(sc.coverage(7, 4, 10), 1)
        self.assertAlmostEqual(sc.coverage(5, 10, 4), .9)
        self.assertEqual(sc.coverage(0, 10, 10), 0)
        self.assertEqual(sc.coverage(10, 10, 10), 1)

    def test_coverage_monotonic_and_knees(self):
        knee = sc.coverage_knee(4, 10)
        self.assertEqual(knee, {'plateau_ends_ms': 3, 'full_ms': 7, 'coverage_at_plateau': .6})
        values = [sc.coverage(i/10, 4, 10) for i in range(100)]
        self.assertTrue(all(0 <= a <= b <= 1 for a,b in zip(values, values[1:])))
        for w, h, f in [(-1, 1, 2), (1, 0, 2), (1, 2, float('inf'))]:
            with self.subTest(w=w), self.assertRaises(sc.SkewError): sc.coverage(w, h, f)

if __name__ == '__main__': unittest.main()
