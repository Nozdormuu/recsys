"""Классические алгоритмы рекомендаций (прошлый семестр).

Основные алгоритмы в «чистом виде» (собственная реализация):
    * FP-Growth — майнинг частых наборов и ассоциативных правил;
    * 1R — одно правило по одному признаку.

Дополнительно (как baseline для сравнения):
    * Popularity, Item-CF, User-CF, SVD.
"""
from .fpgrowth import PureFPGrowthRecommender, mine_frequent_itemsets
from .one_r import OneRRecommender, OneRRule
from .rank_fusion import rrf_fuse
from .recommenders import (
    ItemCFRecommender,
    PopularityRecommender,
    SVDRecommender,
    UserCFRecommender,
)

# Первыми идут алгоритмы «в чистом виде» из курса, затем baseline'ы.
PURE_MODELS = {
    "fpg_pure": PureFPGrowthRecommender,
    "one_r": OneRRecommender,
}

BASELINE_MODELS = {
    "popularity": PopularityRecommender,
    "item_cf": ItemCFRecommender,
    "user_cf": UserCFRecommender,
    "svd": SVDRecommender,
}

CLASSIC_MODELS = {**PURE_MODELS, **BASELINE_MODELS}


def make_model(name: str, cfg=None):
    """Фабрика: алгоритмы «в чистом виде» получают общий cfg эксперимента."""
    if name in PURE_MODELS:
        return PURE_MODELS[name](cfg=cfg)
    return BASELINE_MODELS[name]()


__all__ = [
    "PureFPGrowthRecommender",
    "OneRRecommender",
    "OneRRule",
    "mine_frequent_itemsets",
    "PopularityRecommender",
    "ItemCFRecommender",
    "UserCFRecommender",
    "SVDRecommender",
    "PURE_MODELS",
    "BASELINE_MODELS",
    "CLASSIC_MODELS",
    "make_model",
    "rrf_fuse",
]
