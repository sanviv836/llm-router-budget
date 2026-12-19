"""Run: python3 examples/demo.py

Prices/quality below are illustrative placeholders — in real use they come
from provider pricing and your own evaluation results.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from llm_router_budget import (  # noqa: E402
    BudgetTracker,
    ModelProfile,
    RouteRequest,
    Router,
)

router = Router(
    [
        ModelProfile("small", 0.00015, 0.0006, 400, 0.78, 128_000, frozenset({"tools"})),
        ModelProfile("large", 0.0025, 0.01, 1800, 0.93, 200_000, frozenset({"tools", "vision"})),
    ]
)
budget = BudgetTracker(cap_usd=5.0)

for request in (
    RouteRequest(1_200, 300, min_quality=0.7, label="support-triage"),
    RouteRequest(8_000, 1_500, min_quality=0.9, label="complex-reasoning"),
    RouteRequest(2_000, 500, required_capabilities=frozenset({"vision"}), label="document-qa"),
):
    decision = router.route(request)
    budget.reserve(decision.estimated_cost_usd)
    budget.record(decision.estimated_cost_usd)
    print(json.dumps(decision.audit_record(request), indent=2))

print(f"spent=${budget.spent_usd:.4f} remaining=${budget.remaining_usd:.4f} warning={budget.warning}")
