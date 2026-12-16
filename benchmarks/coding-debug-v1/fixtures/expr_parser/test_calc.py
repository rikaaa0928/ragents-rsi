import unittest

from calc import CalcError, evaluate


class TestCalc(unittest.TestCase):
    def test_no_spaces_and_precedence(self) -> None:
        self.assertAlmostEqual(evaluate("1+2*3"), 7.0)
        self.assertAlmostEqual(evaluate("(1+2)*3.5"), 10.5)

    def test_unary_minus(self) -> None:
        self.assertAlmostEqual(evaluate("-5+2"), -3.0)
        self.assertAlmostEqual(evaluate("-(3+4)*2"), -14.0)
        self.assertAlmostEqual(evaluate("10--2"), 12.0)

    def test_errors(self) -> None:
        with self.assertRaises(CalcError):
            evaluate("")
        with self.assertRaises(CalcError):
            evaluate("(1+2")
        with self.assertRaises(CalcError):
            evaluate("4/0")


if __name__ == "__main__":
    unittest.main()
