"""Единый бенчмарк: классические алгоритмы + A1/A2/A3 + гибрид.

Считает Precision@N / Recall@N / MAP@N / HitRate@N / Coverage на том же
temporal split, что и основной эксперимент, и сохраняет единую таблицу
``reports/tables/benchmark_<tag>.csv`` (её читает UI).

    .venv\\Scripts\\python.exe scripts\\benchmark_all.py --tag smoke
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.classic import CLASSIC_MODELS, make_model  # noqa: E402
from src.classic.rank_fusion import rrf_fuse  # noqa: E402
from src.config import ARTIFACTS_DIR, REPORTS_DIR, default_config  # noqa: E402
from src.data.loader import load_all  # noqa: E402
from src.data.split import build_split  # noqa: E402
from src.evaluation.metrics import evaluate_recommendations  # noqa: E402
from src.demo.bundle import config_from_meta  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("benchmark")

KIND = {
    "fpg_pure": "pure",
    "one_r": "pure",
    "popularity": "classic",
    "item_cf": "classic",
    "user_cf": "classic",
    "svd": "classic",
    "hybrid": "mix",
    "A1": "spec",
    "A2": "spec",
    "A3": "spec",
}


def load_arch_recs(tag: str, split, n: int) -> dict[str, dict[int, list[int]]]:
    path = Path(ARTIFACTS_DIR) / f"topn_{tag}.parquet"
    if not path.exists():
        log.warning("нет %s — архитектуры A1/A2/A3 не попадут в бенчмарк", path.name)
        return {}
    df = pd.read_parquet(path)
    out: dict[str, dict[int, list[int]]] = {}
    for model, sub in df.groupby("model", sort=False):
        recs: dict[int, list[int]] = {}
        for uid, items in zip(sub["user_id"].to_numpy(), sub["items"].to_numpy()):
            text = str(items).strip()
            ids = [int(v) for v in text.split()] if text else []
            recs[int(uid)] = ids[: max(n, 30)]
        out[str(model)] = recs
    return out


def measure(model, split, users: list[int], n_rec: int) -> tuple[dict[int, list[int]], float]:
    recs: dict[int, list[int]] = {}
    started = time.perf_counter()
    for u in users:
        basket = sorted(split.history_items[u])
        recs[u] = [int(i) for i, _ in model.recommend(basket, n=n_rec)]
    elapsed = (time.perf_counter() - started) * 1000.0
    return recs, elapsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="smoke")
    parser.add_argument("--n", type=int, default=None)
    args = parser.parse_args()

    cfg = config_from_meta(args.tag) or default_config()
    n = args.n or cfg.n_recommendations
    n_rec = max(n * 3, 30)

    data = load_all(cfg)
    split = build_split(cfg, data)
    products = data["products"]
    catalog = int(products["product_id"].nunique())
    users = list(split.users)

    rows: list[dict] = []
    latencies: dict[str, float] = {}

    log.info("classic models on %d users (N=%d)", len(users), n)
    classic_recs: dict[str, dict[int, list[int]]] = {}
    for name in CLASSIC_MODELS:
        model = make_model(name, cfg).fit(split, products)
        t0 = time.perf_counter()
        recs: dict[int, list[int]] = {}
        for u in users:
            basket = sorted(split.history_items[u])
            recs[u] = [int(i) for i, _ in model.recommend(basket, n=n)]
        latencies[name] = (time.perf_counter() - t0) * 1000.0
        classic_recs[name] = recs
        log.info("  %-12s inference %.1fs", name, latencies[name] / 1000)

    arch_recs = load_arch_recs(args.tag, split, n)

    if "fpg_pure" in classic_recs and "one_r" in classic_recs:
        hybrid: dict[int, list[int]] = {}
        for u in users:
            fused = rrf_fuse(
                [classic_recs["fpg_pure"].get(u, []), classic_recs["one_r"].get(u, [])],
                n=n,
                weights=[1.0, 0.8],
            )
            hybrid[u] = [i for i, _ in fused]
        classic_recs["hybrid"] = hybrid
        latencies["hybrid"] = latencies.get("fpg_pure", 0.0) + latencies.get("one_r", 0.0)

    extra_path = Path(REPORTS_DIR) / "tables" / f"extra_metrics_{args.tag}.csv"
    extra = pd.read_csv(extra_path) if extra_path.exists() else pd.DataFrame()
    extra_lat = {str(r["model"]): float(r["latency_ms"]) for _, r in extra.iterrows()} if len(extra) else {}

    for name, recs in classic_recs.items():
        val = evaluate_recommendations(name, recs, split.val_items, users, catalog, n)
        test = evaluate_recommendations(name, recs, split.test_items, users, catalog, n)
        rows.append(
            {
                "model": name,
                "kind": KIND.get(name, "classic"),
                "val_" + f"precision@{n}": val[f"precision@{n}"],
                "val_" + f"recall@{n}": val[f"recall@{n}"],
                "val_" + f"map@{n}": val[f"map@{n}"],
                "val_" + f"hit_rate@{n}": val[f"hit_rate@{n}"],
                "val_coverage": val["coverage"],
                "test_" + f"precision@{n}": test[f"precision@{n}"],
                "test_" + f"recall@{n}": test[f"recall@{n}"],
                "test_" + f"map@{n}": test[f"map@{n}"],
                "test_" + f"hit_rate@{n}": test[f"hit_rate@{n}"],
                "test_coverage": test["coverage"],
                "latency_ms": round(latencies.get(name, 0.0), 2),
                "latency_source": "inference",
            }
        )

    for name in ("A1", "A2", "A3"):
        recs = arch_recs.get(name)
        if not recs:
            continue
        val = evaluate_recommendations(name, recs, split.val_items, users, catalog, n)
        test = evaluate_recommendations(name, recs, split.test_items, users, catalog, n)
        rows.append(
            {
                "model": name,
                "kind": KIND[name],
                "val_" + f"precision@{n}": val[f"precision@{n}"],
                "val_" + f"recall@{n}": val[f"recall@{n}"],
                "val_" + f"map@{n}": val[f"map@{n}"],
                "val_" + f"hit_rate@{n}": val[f"hit_rate@{n}"],
                "val_coverage": val["coverage"],
                "test_" + f"precision@{n}": test[f"precision@{n}"],
                "test_" + f"recall@{n}": test[f"recall@{n}"],
                "test_" + f"map@{n}": test[f"map@{n}"],
                "test_" + f"hit_rate@{n}": test[f"hit_rate@{n}"],
                "test_coverage": test["coverage"],
                "latency_ms": round(extra_lat.get(name, 0.0), 2),
                "latency_source": "pipeline",
            }
        )

    df = pd.DataFrame(rows)
    out_dir = Path(REPORTS_DIR) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"benchmark_{args.tag}.csv"
    df.sort_values(f"val_precision@{n}", ascending=False).to_csv(out_path, index=False)
    log.info("saved %s", out_path)
    with pd.option_context("display.width", 200):
        print(df.sort_values(f"val_precision@{n}", ascending=False).to_string(index=False))


if __name__ == "__main__":
    main()
