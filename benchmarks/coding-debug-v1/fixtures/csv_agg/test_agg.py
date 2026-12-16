import unittest

from agg import summarize_csv


class TestCsvAgg(unittest.TestCase):
    def test_quoted_and_blank_lines(self) -> None:
        csv_data = 'category,amount\n"food, dining",12.50\n\ntravel, -3.25\n"food, dining", 2.50\n'
        self.assertEqual(summarize_csv(csv_data), {"food, dining": 15.0, "travel": -3.25})


if __name__ == "__main__":
    unittest.main()
