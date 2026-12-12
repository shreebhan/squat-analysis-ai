import unittest

from services.geometry import (
    calculate_angle,
    calculate_torso_angle,
    midpoint,
    is_visible,
)


class TestGeometry(unittest.TestCase):

    def test_right_angle(self):
        angle = calculate_angle((1, 0), (0, 0), (0, 1))
        self.assertEqual(angle, 90.0)

    def test_straight_angle(self):
        angle = calculate_angle((-1, 0), (0, 0), (1, 0))
        self.assertEqual(angle, 180.0)

    def test_zero_length_segment(self):
        angle = calculate_angle((0, 0), (0, 0), (1, 1))
        self.assertIsNone(angle)

    def test_midpoint(self):
        self.assertEqual(midpoint((0, 0), (4, 6)), (2, 3))

    def test_torso_angle(self):
        angle = calculate_torso_angle((0, 0), (1, 1))
        self.assertEqual(angle, 45.0)

    def test_visibility(self):
        self.assertTrue(is_visible(0.9))
        self.assertFalse(is_visible(0.2))
        self.assertFalse(is_visible(None))


if __name__ == "__main__":
    unittest.main()
