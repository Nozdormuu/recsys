"""Демо-слой рекомендательной системы (бандл + сервис для UI)."""
from .bundle import DemoBundle, build_bundle, load_or_build
from .service import (
    ALGORITHMS,
    find_demo_user,
    lucky_users,
    recommend,
    sample_random,
    sample_users,
    search_products,
    user_preview,
)

__all__ = [
    "DemoBundle",
    "build_bundle",
    "load_or_build",
    "ALGORITHMS",
    "recommend",
    "search_products",
    "user_preview",
    "sample_users",
    "sample_random",
    "lucky_users",
    "find_demo_user",
]
