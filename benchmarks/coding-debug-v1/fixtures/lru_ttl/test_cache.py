import unittest

from ttl_cache import TTLCache


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        self.now += delta


class TestTTLCache(unittest.TestCase):
    def test_update_existing_key_does_not_evict_other_key(self) -> None:
        clock = FakeClock()
        c = TTLCache(capacity=2, ttl_seconds=10.0, clock=clock)
        c.set("a", 1)
        c.set("b", 2)
        c.set("a", 10)
        self.assertEqual(c.get("a"), 10)
        self.assertEqual(c.get("b"), 2)

    def test_zero_capacity(self) -> None:
        clock = FakeClock()
        c = TTLCache(capacity=0, ttl_seconds=10.0, clock=clock)
        c.set("a", 1)
        self.assertIsNone(c.get("a"))
        self.assertEqual(len(c), 0)

    def test_expiry_at_exact_boundary_and_len(self) -> None:
        clock = FakeClock(100.0)
        c = TTLCache(capacity=2, ttl_seconds=5.0, clock=clock)
        c.set("x", 42)
        clock.advance(5.0)
        self.assertEqual(len(c), 0)
        self.assertIsNone(c.get("x"))


if __name__ == "__main__":
    unittest.main()
