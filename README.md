# LLM Router Budget

Cost/latency-aware model routing for production LLM systems: each request
declares its quality floor, latency ceiling, cost cap, and required
capabilities; the router picks the best feasible model, returns an ordered
fallback chain, explains every rejection, and emits a JSON audit record.
Includes a hard budget tracker (fail fast before the call, not on the
invoice) and per-provider circuit breakers.

The production lesson behind it: LLM spend usually blows up because every
request goes to the biggest model. Most requests — triage, extraction,
classification — do not need it. Routing makes that decision explicit,
measurable, and reviewable instead of tribal knowledge.

## Quickstart

```bash
python3 examples/demo.py
python3 -m unittest discover -s tests -v
```

No third-party dependencies; Python 3.10+.

```python
from llm_router_budget import ModelProfile, RouteRequest, Router

router = Router([
    ModelProfile("small", 0.00015, 0.0006, 400, 0.78, 128_000, frozenset({"tools"})),
    ModelProfile("large", 0.0025, 0.01, 1800, 0.93, 200_000, frozenset({"tools", "vision"})),
])
decision = router.route(RouteRequest(1_200, 300, min_quality=0.7, label="triage"))
decision.model.name          # "small"
decision.fallbacks           # (large,) — ordered retry chain
decision.rejected            # why each other model was excluded
```

## How routing decides

1. **Hard filters first** — quality floor, p95 latency ceiling, per-request
   cost cap, context window, required capabilities, open circuit breakers.
   A model that fails any of these is never chosen, whatever its score.
2. **Weighted score among feasible models** — normalized cost and latency
   minus quality. Weights are constructor arguments, so the trade-off is a
   reviewed decision, not a magic constant.
3. **Nothing feasible is an error with reasons** (`NoFeasibleModel`), not a
   silent downgrade below the quality floor.

## What's inside

| Piece | What it does |
|---|---|
| `Router.route()` | Feasibility filter + weighted ranking + fallback chain |
| `RouteDecision.audit_record()` | JSON record of choice, estimate, fallbacks, rejections |
| `BudgetTracker` | Spend cap, pre-call `reserve()`, 80% warning threshold |
| `CircuitBreaker` | Excludes failing providers, probes after cooldown (injectable clock) |

## Honest limitations

- Quality scores and prices are **caller-supplied** — from your own evals
  and current provider pricing. The demo numbers are illustrative
  placeholders, not benchmark claims.
- Latency is a static p95 input, not live measurement. Feeding real
  observed latency back into profiles is the natural next step.
- Token counts are estimates supplied by the caller; pair with a real
  tokenizer per provider for tighter cost caps.

## Roadmap

- Observed-latency/quality feedback loop updating profiles from audit logs
- Per-tenant budgets and rate limits
- Shadow routing: log what a new policy *would* pick before enforcing it

MIT-style use; no warranty.
