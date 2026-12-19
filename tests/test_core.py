import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from llm_router_budget import (  # noqa: E402
    BudgetExceeded,
    BudgetTracker,
    CircuitBreaker,
    ModelProfile,
    NoFeasibleModel,
    RouteRequest,
    Router,
)

SMALL = ModelProfile("small", 0.00015, 0.0006, 400, 0.78, 128_000, frozenset({"tools"}))
LARGE = ModelProfile("large", 0.0025, 0.01, 1800, 0.93, 200_000, frozenset({"tools", "vision"}))
ROUTER = Router([SMALL, LARGE])


class RoutingTests(unittest.TestCase):
    def test_cheap_request_uses_small_model(self):
        decision = ROUTER.route(RouteRequest(1_000, 300, min_quality=0.7))
        self.assertEqual(decision.model.name, "small")
        self.assertEqual([m.name for m in decision.fallbacks], ["large"])

    def test_quality_floor_forces_large_model(self):
        decision = ROUTER.route(RouteRequest(1_000, 300, min_quality=0.9))
        self.assertEqual(decision.model.name, "large")
        self.assertIn("small", decision.rejected)

    def test_capability_requirement(self):
        decision = ROUTER.route(
            RouteRequest(500, 200, required_capabilities=frozenset({"vision"}))
        )
        self.assertEqual(decision.model.name, "large")

    def test_latency_ceiling(self):
        decision = ROUTER.route(RouteRequest(500, 200, max_latency_ms=500))
        self.assertEqual(decision.model.name, "small")

    def test_cost_cap_can_make_nothing_feasible(self):
        with self.assertRaises(NoFeasibleModel) as ctx:
            ROUTER.route(RouteRequest(100_000, 10_000, max_cost_usd=0.01))
        self.assertEqual(set(ctx.exception.reasons), {"small", "large"})

    def test_context_window_enforced(self):
        with self.assertRaises(NoFeasibleModel):
            ROUTER.route(RouteRequest(500_000, 1_000))

    def test_cost_estimate(self):
        self.assertAlmostEqual(SMALL.estimate_cost(2_000, 1_000), 0.0003 + 0.0006)

    def test_audit_record_is_plain_data(self):
        request = RouteRequest(100, 50, label="triage")
        record = ROUTER.route(request).audit_record(request)
        self.assertEqual(record["label"], "triage")
        self.assertIn("estimated_cost_usd", record)

    def test_invalid_quality_rejected(self):
        with self.assertRaises(ValueError):
            ModelProfile("bad", 1, 1, 100, 1.5, 1_000)


class BudgetTests(unittest.TestCase):
    def test_reserve_and_record(self):
        budget = BudgetTracker(10.0)
        budget.reserve(4.0)
        budget.record(4.0)
        self.assertEqual(budget.remaining_usd, 6.0)
        self.assertFalse(budget.warning)

    def test_warning_threshold(self):
        budget = BudgetTracker(10.0, warn_at=0.8)
        budget.record(8.5)
        self.assertTrue(budget.warning)

    def test_over_cap_reservation_fails_fast(self):
        budget = BudgetTracker(1.0)
        budget.record(0.9)
        with self.assertRaises(BudgetExceeded):
            budget.reserve(0.2)


class CircuitBreakerTests(unittest.TestCase):
    def test_opens_after_threshold_and_recovers(self):
        now = [0.0]
        breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=30, clock=lambda: now[0])
        breaker.record_failure()
        self.assertTrue(breaker.allow())
        breaker.record_failure()
        self.assertFalse(breaker.allow())
        now[0] = 31.0
        self.assertTrue(breaker.allow())

    def test_open_breaker_excludes_model_from_routing(self):
        breaker = CircuitBreaker(failure_threshold=1)
        breaker.record_failure()
        router = Router([SMALL, LARGE], breakers={"small": breaker})
        decision = router.route(RouteRequest(100, 50))
        self.assertEqual(decision.model.name, "large")
        self.assertIn("circuit breaker open", decision.rejected["small"])

    def test_success_resets_failures(self):
        breaker = CircuitBreaker(failure_threshold=2)
        breaker.record_failure()
        breaker.record_success()
        breaker.record_failure()
        self.assertTrue(breaker.allow())


if __name__ == "__main__":
    unittest.main()
