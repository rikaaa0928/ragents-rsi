from __future__ import annotations


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or touching closed integer intervals [(start, end), ...]."""
    if not intervals:
        return []
    # BUG 1: sorts by default tuple order fine, but mutates/skips touching intervals (`<=` vs `<`)
    # and skips validating start <= end
    sorted_iv = sorted(intervals)
    merged = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        prev_s, prev_e = merged[-1]
        if start < prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged
