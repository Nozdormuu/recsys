from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models.explain import ExplainerReport


@dataclass
class ArchResult:
    name: str
    top_n: dict[int, list[int]]
    candidates: dict[int, list[int]]
    explainers: list[ExplainerReport] = field(default_factory=list)
    latency_ms: float = 0.0
    fallback_users: int = 0
    extras: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def empty_share(self) -> float:
        if not self.candidates:
            return 1.0
        return float(np.mean([1.0 if not v else 0.0 for v in self.candidates.values()]))
