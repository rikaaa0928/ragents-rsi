import unittest

from semver import compare_semver, sort_semver


class TestSemver(unittest.TestCase):
    def test_numeric_and_build_metadata(self) -> None:
        self.assertEqual(compare_semver("1.2.0+build.1", "1.2.0+build.99"), 0)
        self.assertEqual(compare_semver("1.10.0", "1.2.0"), 1)

    def test_prerelease_precedence(self) -> None:
        ordered = [
            "1.0.0-alpha",
            "1.0.0-alpha.1",
            "1.0.0-alpha.beta",
            "1.0.0-beta",
            "1.0.0-beta.2",
            "1.0.0-beta.11",
            "1.0.0-rc.1",
            "1.0.0",
        ]
        self.assertEqual(sort_semver(list(reversed(ordered))), ordered)


if __name__ == "__main__":
    unittest.main()
