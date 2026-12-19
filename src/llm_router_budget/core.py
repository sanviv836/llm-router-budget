"""Route each request to the cheapest model that still meets its SLOs.

Production LLM cost problems are usually routing problems: every request
goes to the biggest model because nobody wrote down which requests actually
need it. This module makes the trade-off explicit — a request declares its
quality floor, latency ceiling, budget, and required capabilities, and the
router picks the best feasible model or explains why none qualifies.

Quality scores and prices are caller-supplied inputs (from your own evals
and provider pricing), never baked-in benchmark claims.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Callable


class NoFeasibleModel(Exception):
    """Raised when no model satisfies a request; carries per-model reasons."""

    def __init__(self, reasons: dict[str, list[str]]):
        self.reasons = reasons
        detail = "; ".join(f"{name}: {', '.join(why)}" for name, why in reasons.items())
        super().__init__(f"no feasible model ({detail})")


class BudgetExceeded(Exception):
    pass


@dataclass(frozen=True)
class ModelProfile:
    name: str
    input_cost_per_1k: float   # USD
    output_cost_per_1k: float  # USD
    p95_latency_ms: float
    quality: float             # 0..1, from the caller's own evaluations
    context_tokens: int
    capabilities: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not 0.0 <= self.quality <= 1.0:
            raise ValueError("quality must be between 0 and 1")
        if min(self.input_cost_per_1k, self.output_cost_per_1k) < 0:
            raise ValueError("costs must be non-negative")

    def estimate_cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1000 * self.input_cost_per_1k
            + output_tokens / 1000 * self.output_cost_per_1k
        )


@dataclass(frozen=True)
class RouteRequest:
    input_tokens: int
    expected_output_tokens: int
    min_quality: float = 0.0
    max_latency_ms: float | None = None
    max_cost_usd: float | None = None
    required_capabilities: frozenset[str] = frozenset()
    label: str = ""


@dataclass(frozen=True)
class RouteDecision:
    model: ModelProfile
    estimated_cost_usd: float
    fallbacks: tuple[ModelProfile, ...]
    rejected: dict[str, list[str]] = field(default_factory=dict)

    def audit_record(self, request: RouteRequest) -> dict:
        """JSON-serializable record: why this model, what it should cost."""
        return {
            "label": request.label,
            "model": self.model.name,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "fallbacks": [m.name for m in self.fallbacks],
            "rejected": self.rejected,
            "request": {
                **asdict(request),
                "required_capabilities": sorted(request.required_capabilities),
            },
        }


class Router:
    """Weighted scoring over feasible models only.

    Feasibility (quality floor, latency ceiling, cost cap, context window,
    capabilities, circuit breaker) is a hard filter. Among feasible models,
    lower cost and latency win, higher quality wins; weights are explicit
    constructor arguments so the trade-off is reviewable, not magic.
    """

    def __init__(
        self,
        models: list[ModelProfile],
        *,
        cost_weight: float = 1.0,
        latency_weight: float = 0.3,
        quality_weight: float = 0.5,
        breakers: dict[str, "CircuitBreaker"] | None = None,
    ):
        if not models:
            raise ValueError("at least one model is required")
        self.models = models
        self.cost_weight = cost_weight
        self.latency_weight = latency_weight
        self.quality_weight = quality_weight
        self.breakers = breakers or {}

    def _rejection_reasons(self, model: ModelProfile, request: RouteRequest) -> list[str]:
        reasons: list[str] = []
        breaker = self.breakers.get(model.name)
        if breaker is not None and not breaker.allow():
            reasons.append("circuit breaker open")
        if model.quality < request.min_quality:
            reasons.append(f"quality {model.quality} < floor {request.min_quality}")
        if request.max_latency_ms is not None and model.p95_latency_ms > request.max_latency_ms:
            reasons.append(f"p95 {model.p95_latency_ms}ms > ceiling {request.max_latency_ms}ms")
        cost = model.estimate_cost(request.input_tokens, request.expected_output_tokens)
        if request.max_cost_usd is not None and cost > request.max_cost_usd:
            reasons.append(f"estimated ${cost:.4f} > cap ${request.max_cost_usd:.4f}")
        if request.input_tokens + request.expected_output_tokens > model.context_tokens:
            reasons.append("request exceeds context window")
        missing = request.required_capabilities - model.capabilities
        if missing:
            reasons.append(f"missing capabilities: {', '.join(sorted(missing))}")
        return reasons

    def route(self, request: RouteRequest) -> RouteDecision:
        feasible: list[ModelProfile] = []
        rejected: dict[str, list[str]] = {}
        for model in self.models:
            reasons = self._rejection_reasons(model, request)
            if reasons:
                rejected[model.name] = reasons
            else:
                feasible.append(model)
        if not feasible:
            raise NoFeasibleModel(rejected)

        max_cost = max(
            m.estimate_cost(request.input_tokens, request.expected_output_tokens)
            for m in feasible
        ) or 1.0
        max_latency = max(m.p95_latency_ms for m in feasible) or 1.0

        def score(model: ModelProfile) -> float:
            cost = model.estimate_cost(request.input_tokens, request.expected_output_tokens)
            return (
                self.cost_weight * (cost / max_cost)
                + self.latency_weight * (model.p95_latency_ms / max_latency)
                - self.quality_weight * model.quality
            )

        ranked = sorted(feasible, key=lambda m: (score(m), m.name))
        chosen = ranked[0]
        return RouteDecision(
            model=chosen,
            estimated_cost_usd=chosen.estimate_cost(
                request.input_tokens, request.expected_output_tokens
            ),
            fallbacks=tuple(ranked[1:]),
            rejected=rejected,
        )


class BudgetTracker:
    """Hard spend cap with an early-warning threshold.

    ``reserve`` checks before a call is made so a runaway loop fails fast
    instead of discovering the overage on the invoice.
    """

    def __init__(self, cap_usd: float, *, warn_at: float = 0.8):
        if cap_usd <= 0:
            raise ValueError("cap_usd must be positive")
        if not 0 < warn_at <= 1:
            raise ValueError("warn_at must be in (0, 1]")
        self.cap_usd = cap_usd
        self.warn_at = warn_at
        self.spent_usd = 0.0

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)

    @property
    def warning(self) -> bool:
        return self.spent_usd >= self.warn_at * self.cap_usd

    def reserve(self, estimated_cost_usd: float) -> None:
        if estimated_cost_usd < 0:
            raise ValueError("estimated cost must be non-negative")
        if self.spent_usd + estimated_cost_usd > self.cap_usd:
            raise BudgetExceeded(
                f"estimated ${estimated_cost_usd:.4f} exceeds remaining "
                f"${self.remaining_usd:.4f} of ${self.cap_usd:.2f} cap"
            )

    def record(self, actual_cost_usd: float) -> None:
        if actual_cost_usd < 0:
            raise ValueError("actual cost must be non-negative")
        self.spent_usd += actual_cost_usd


class CircuitBreaker:
    """Stop routing to a failing provider; probe again after a cooldown.

    The clock is injectable so behavior is testable without sleeping.
    """

    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        cooldown_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive")
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self._failures = 0
        self._opened_at: float | None = None

    def allow(self) -> bool:
        if self._opened_at is None:
            return True
        if self.clock() - self._opened_at >= self.cooldown_seconds:
            self._opened_at = None
            self._failures = 0
            return True
        return False

    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.failure_threshold:
            self._opened_at = self.clock()

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
