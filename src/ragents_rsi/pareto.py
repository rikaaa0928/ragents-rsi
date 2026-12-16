from __future__ import annotations

from .models import EvalRunSummary, EvalSplit, FrontierEntry, HarnessBundle, RunTrace


def _dominates(a: FrontierEntry, b: FrontierEntry) -> bool:
    """True if `a` Pareto-dominates `b` on (dev_pass_rate↑, total_tokens↓, avg_wall_time_ms↓)."""
    ge_all = (
        a.dev_pass_rate >= b.dev_pass_rate
        and a.total_tokens <= b.total_tokens
        and a.avg_wall_time_ms <= b.avg_wall_time_ms
    )
    gt_one = (
        a.dev_pass_rate > b.dev_pass_rate
        or a.total_tokens < b.total_tokens
        or a.avg_wall_time_ms < b.avg_wall_time_ms
    )
    return ge_all and gt_one


def make_frontier_entry(
    bundle: HarnessBundle,
    summary: EvalRunSummary,
    traces: list[RunTrace],
    *,
    iteration: int,
    promoted: bool,
) -> FrontierEntry:
    dev_passed_ids = sorted(
        t.task_id for t in traces if t.split == EvalSplit.DEV and t.passed
    )
    return FrontierEntry(
        harness_id=bundle.harness_id(),
        harness_name=bundle.name,
        eval_run_id=summary.eval_run_id,
        iteration=iteration,
        parent_harness_id=bundle.parent_harness_id,
        dev_pass_rate=summary.dev.pass_rate,
        holdout_pass_rate=summary.holdout.pass_rate if summary.holdout.total else None,
        total_tokens=summary.total_tokens,
        avg_wall_time_ms=summary.avg_wall_time_ms,
        infra_errors=summary.infra_errors,
        passed_task_ids=dev_passed_ids,
        promoted=promoted,
        bundle=bundle,
    )


class ParetoArchive:
    """Tracks Pareto frontier + per-task complementary winners for Propose-Probe-Compose."""

    def __init__(self) -> None:
        self.entries: list[FrontierEntry] = []
        self._seen_harness_ids: set[str] = set()

    def contains_harness(self, harness_id: str) -> bool:
        return harness_id in self._seen_harness_ids

    def add(self, entry: FrontierEntry) -> None:
        self.entries.append(entry)
        self._seen_harness_ids.add(entry.harness_id)

    def frontier(self, *, only_safe_or_promoted: bool = False) -> list[FrontierEntry]:
        pool = [e for e in self.entries if not only_safe_or_promoted or e.promoted]
        healthy = [e for e in pool if e.infra_errors == 0 and e.dev_pass_rate > 0.0]
        if healthy:
            pool = healthy
        if not pool:
            return []
        non_dominated: list[FrontierEntry] = []
        for cand in pool:
            if not any(_dominates(other, cand) for other in pool if other is not cand):
                non_dominated.append(cand)
        return sorted(
            non_dominated,
            key=lambda e: (-e.dev_pass_rate, e.total_tokens, e.avg_wall_time_ms),
        )

    def best_promoted(self) -> FrontierEntry | None:
        promoted = [e for e in self.entries if e.promoted]
        if not promoted:
            return None
        return min(
            promoted,
            key=lambda e: (-e.dev_pass_rate, e.total_tokens, e.avg_wall_time_ms, e.iteration),
        )

    def select_parent(self) -> FrontierEntry | None:
        """Select strongest promoted parent (falling back to best frontier entry)."""
        best = self.best_promoted()
        if best is not None:
            return best
        front = self.frontier()
        return front[0] if front else None

    def find_complementary_pair(self) -> tuple[FrontierEntry, FrontierEntry] | None:
        """Find two archive entries whose dev solved task sets strictly complement each other,
        or where one improves skills/prompt and the other optimizes Level-2 interceptor/model."""
        if len(self.entries) < 2:
            return None

        best_pair: tuple[FrontierEntry, FrontierEntry] | None = None
        best_union_gain = 0

        for i, a in enumerate(self.entries):
            set_a = set(a.passed_task_ids)
            for b in self.entries[i + 1 :]:
                set_b = set(b.passed_task_ids)
                union_len = len(set_a | set_b)
                gain = union_len - max(len(set_a), len(set_b))
                if gain > best_union_gain:
                    best_union_gain = gain
                    best_pair = (a, b)

        if best_pair is not None:
            return best_pair

        # Second opportunity: compose Level-1 skill/prompt leader with Level-2 cost/latency leader
        front = [
            e
            for e in self.frontier()
            if e.infra_errors == 0 and e.dev_pass_rate > 0.0 and e.total_tokens > 0
        ]
        if len(front) >= 2:
            acc_leader = max(front, key=lambda e: (e.dev_pass_rate, -e.total_tokens))
            eligible_cost = [e for e in front if e.dev_pass_rate >= acc_leader.dev_pass_rate]
            if eligible_cost:
                cost_leader = min(eligible_cost, key=lambda e: (e.total_tokens, e.avg_wall_time_ms))
                if acc_leader.harness_id != cost_leader.harness_id:
                    return (acc_leader, cost_leader)
        return None
