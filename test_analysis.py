import unittest
import numpy as np
from analysis import analyze, synthetic_image


class BeamTests(unittest.TestCase):
    def test_gaussian_d4sigma(self):
        y, x = np.ogrid[:201, :301]
        xc, yc, wx, wy = 151.5, 99.3, 30, 20
        img = 900*np.exp(-2*((x-xc)**2/wx**2 + (y-yc)**2/wy**2))
        m = analyze(img, roi=(xc, yc, 95))
        self.assertTrue(m.valid)
        self.assertAlmostEqual(m.centroid_x, xc, places=4)
        self.assertAlmostEqual(m.centroid_y, yc, places=4)
        self.assertAlmostEqual(m.d4x_um, 2*wx*2.2, places=4)
        self.assertAlmostEqual(m.d4y_um, 2*wy*2.2, places=4)

    def test_dark_and_no_signal(self):
        img = np.full((20, 20), 12, dtype=np.uint16)
        m = analyze(img, roi=(10, 10, 6), dark=img.copy())
        self.assertFalse(m.valid)
        self.assertEqual(m.integrated_counts, 0)

    def test_saturation_roi(self):
        img = np.zeros((30, 30), dtype=np.uint16)
        img[15, 15] = img[0, 0] = 1023
        m = analyze(img, roi=(15, 15, 8))
        self.assertEqual(m.saturated_roi, 1)
        self.assertEqual(m.saturated_full, 2)

    def test_simulation_is_valid(self):
        img = synthetic_image()
        self.assertEqual(img.dtype, np.uint16)
        m = analyze(img, roi=(320, 240, 155))
        self.assertTrue(m.valid)
        self.assertEqual(m.saturated_full, 0)
        self.assertGreater(m.d4x_um, m.d4y_um)


if __name__ == "__main__":
    unittest.main()
