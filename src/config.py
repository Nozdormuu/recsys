"""Единая конфигурация экспериментов A1/A2/A3.

Все архитектуры обязаны читать параметры только отсюда: единый split,
одинаковые пользовательские признаки, одинаковые N / seed / пороги.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "датасеты"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"
MEMORY_DIR = BASE_DIR / "memory"

for _d in (ARTIFACTS_DIR, REPORTS_DIR, MEMORY_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Config:
    seed: int = 42
    n_recommendations: int = 10

    n_users: int = 20000
    min_orders_history: int = 2
    cold_start_max_orders: int = 3

    k_min: int = 3
    k_max: int = 9
    k_step: int = 1

    min_support: float = 0.002
    min_confidence: float = 0.05
    min_lift: float = 1.0
    max_itemset_len: int = 3
    max_rule_antecedent_len: int = 2

    transaction_level: str = "user"
    antecedent_match: str = "subset"

    max_candidates: int = 200
    top_k_categories: int = 5
    nb_target: str = "department"

    cluster_min_users: int = 300
    nb_smoothing: float = 1.0
    n_bins: int = 5
    max_available_memory_gb: float = 6.0

    explainer_max_depth: int = 4
    explainer_min_samples_leaf: int = 50
    explainer_train_rows: int = 120000
    stability_bootstrap: int = 5

    prepopularity_min_orders: int = 5
    cache_dir: Path = field(default=ARTIFACTS_DIR / "cache")
    tables_dir: Path = field(default=REPORTS_DIR / "tables")

    def __post_init__(self) -> None:
        for p in (self.cache_dir, self.tables_dir):
            Path(p).mkdir(parents=True, exist_ok=True)

    @property
    def paths(self) -> dict[str, Path]:
        return {
            "orders": DATA_DIR / "orders.csv",
            "order_products_prior": DATA_DIR / "order_products__prior.csv",
            "order_products_train": DATA_DIR / "order_products__train.csv",
            "products": DATA_DIR / "products.csv",
            "aisles": DATA_DIR / "aisles.csv",
            "departments": DATA_DIR / "departments.csv",
            "sample_submission": DATA_DIR / "sample_submission.csv",
        }


def default_config() -> Config:
    """Конфиг из переменных окружения (для быстрых смоук-прогонов)."""
    overrides: dict[str, object] = {}
    if v := os.getenv("RECSYS_N_USERS"):
        overrides["n_users"] = int(v)
    if v := os.getenv("RECSYS_SEED"):
        overrides["seed"] = int(v)
    if v := os.getenv("RECSYS_N"):
        overrides["n_recommendations"] = int(v)
    if v := os.getenv("RECSYS_MIN_SUPPORT"):
        overrides["min_support"] = float(v)
    if v := os.getenv("RECSYS_MIN_CONFIDENCE"):
        overrides["min_confidence"] = float(v)
    if v := os.getenv("RECSYS_K_MAX"):
        overrides["k_max"] = int(v)
    if v := os.getenv("RECSYS_MAX_CANDIDATES"):
        overrides["max_candidates"] = int(v)
    if v := os.getenv("RECSYS_EXPLAIN_ROWS"):
        overrides["explainer_train_rows"] = int(v)
    if v := os.getenv("RECSYS_BOOTSTRAP"):
        overrides["stability_bootstrap"] = int(v)
    return Config(**overrides)
