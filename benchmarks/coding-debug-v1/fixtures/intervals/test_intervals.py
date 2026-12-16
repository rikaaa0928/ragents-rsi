import unittest

from intervals import merge_intervals


class TestIntervals(unittest.TestCase):
    def test_touching_and_contained(self) -> None:
        self.assertEqual(merge_intervals([(1, 3), (3, 5)]), [(1, 5)])
        self.assertEqual(merge_intervals([(1, 4), (2, 3), (4, 6)]), [(1, 6)])

    def test_unsorted_and_negative(self) -> None:
        self.assertEqual(merge_intervals([(-5, -2), (10, 12), (-3, 0)]), [(-5, 0), (10, 12)])


if __name__ == "__main__":
    unittest.main()
