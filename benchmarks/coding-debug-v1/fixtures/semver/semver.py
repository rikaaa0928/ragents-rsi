from __future__ import annotations


def compare_semver(a: str, b: str) -> int:
    """Compare two SemVer 2.0.0 strings returning -1, 0, or 1."""
    # BUG: lexicographic compare fails for numeric versions (1.10.0 < 1.2.0),
    # prerelease precedence (1.0.0-alpha < 1.0.0), and ignores '+build' stripping!
    if a == b:
        return 0
    return -1 if a < b else 1


def sort_semver(versions: list[str]) -> list[str]:
    from functools import cmp_to_key

    return sorted(versions, key=cmp_to_key(compare_semver))
