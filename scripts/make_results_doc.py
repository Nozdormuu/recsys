"""Генерирует docs/RESULTS.md — текстовый файл с результатами запусков и примерами.

Собирает:
    * конфигурацию прогона (split, seed, N, размеры);
    * описания всех алгоритмов (FP-Growth/1R в чистом виде, A1/A2/A3, baseline);
    * таблицы метрик (валидация и holdout), объяснители, подбор k, cold-start, latency;
    * живые примеры: корзина из 5 товаров -> топ-5 для каждого алгоритма и
      реальный пользователь с подсветкой попаданий.

    .venv\\Scripts\\python.exe scripts\\make_results_doc.py --tag smoke
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd  # noqa: E402

from src.config import REPORTS_DIR  # noqa: E402
from src.demo.bundle import load_or_build  # noqa: E402
from src.demo.service import ALGORITHMS, find_demo_user, recommend  # noqa: E402

DOCS = ROOT / "docs"
TABLES = Path(REPORTS_DIR) / "tables"

DEMO_BASKET_NAMES = [
    "Banana",
    "Organic Strawberries",
    "Bag of Organic Bananas",
    "Organic Baby Spinach",
    "Large Lemon",
]


def _num(value: int | float) -> str:
    """Число с пробелом как разделителем тысяч (1 200, 208 181)."""
    return f"{int(value):,}".replace(",", " ")


def _fmt_value(col: str, v) -> str:
    if isinstance(v, float):
        if col in {"latency_ms", "per_user_ms", "cand_mean", "cand_p50", "cand_p90"}:
            return f"{v:.1f}"
        return f"{v:.5f}"
    return str(v)


def _md_table(df: pd.DataFrame, cols: list[str] | None = None) -> str:
    if df.empty:
        return "_нет данных_"
    view = df[cols] if cols else df
    cols_list = list(view.columns)
    lines = ["| " + " | ".join(str(c) for c in cols_list) + " |"]
    lines.append("|" + "|".join(["---"] * len(cols_list)) + "|")
    for _, row in view.iterrows():
        cells = [_fmt_value(str(c), row[c]) for c in cols_list]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _load_csv(name: str) -> pd.DataFrame:
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _dataset_facts() -> dict[str, int]:
    """Размер исходного датасета (по кэшу ``artifacts/cache/*.parquet``)."""
    cache = ROOT / "artifacts" / "cache"
    facts = {
        "users": 0,
        "orders": 0,
        "prior_orders": 0,
        "train_orders": 0,
        "prior_rows": 0,
        "train_rows": 0,
        "catalog": 0,
    }
    orders_path = cache / "orders.parquet"
    if orders_path.exists():
        orders = pd.read_parquet(orders_path, columns=["order_id", "user_id", "eval_set"])
        facts["orders"] = int(len(orders))
        facts["users"] = int(orders["user_id"].nunique())
        eval_set = orders["eval_set"].astype(str)
        facts["prior_orders"] = int((eval_set == "prior").sum())
        facts["train_orders"] = int((eval_set == "train").sum())
    prior_path = cache / "order_products_prior.parquet"
    if prior_path.exists():
        facts["prior_rows"] = int(len(pd.read_parquet(prior_path, columns=["order_id"])))
    train_path = cache / "order_products_train.parquet"
    if train_path.exists():
        facts["train_rows"] = int(len(pd.read_parquet(train_path, columns=["order_id"])))
    products_path = cache / "products.parquet"
    if products_path.exists():
        facts["catalog"] = int(
            pd.read_parquet(products_path, columns=["product_id"])["product_id"].nunique()
        )
    return facts


def _basket_ids(bundle, names: list[str]) -> list[int]:
    df = bundle.products
    ids: list[int] = []
    for name in names:
        match = df[df["product_name"].str.lower() == name.lower()]
        if match.empty:
            match = df[df["product_name"].str.lower().str.contains(name.lower(), regex=False)]
        if not match.empty:
            ids.append(int(match.iloc[0]["product_id"]))
    return ids


def _render_recommendations(bundle, algorithm: str, basket: list[int], n: int = 5) -> list[str]:
    res = recommend(bundle, algorithm, basket=basket, n=n)
    meta = {a["id"]: a for a in ALGORITHMS}
    title = meta.get(algorithm, {}).get("title", algorithm)
    lines = [f"#### {title}", ""]
    lines.append(f"Кандидатов в пуле: **{res.candidates}**, latency: **{res.latency_ms:.1f} мс**.")
    if res.notes:
        lines.append("")
        for note in res.notes[1:]:
            lines.append(f"- {note}")
    lines.append("")
    lines.append("| # | Товар | Раздел | Скор | Причина |")
    lines.append("|---|---|---|---|---|")
    for i, item in enumerate(res.items, start=1):
        lines.append(
            f"| {i} | {item['name']} | {item['department']} | {item['score_label']} | {item['reason']} |"
        )
    lines.append("")
    return lines


def _render_user_example(bundle, algorithm: str, user_id: int, n: int = 10) -> list[str]:
    res = recommend(bundle, algorithm, user_id=user_id, n=n)
    if not res.ground_truth:
        return []
    meta = {a["id"]: a for a in ALGORITHMS}
    title = meta.get(algorithm, {}).get("title", algorithm)
    lines = [
        f"#### {title} — пользователь #{user_id}",
        "",
        f"История: {res.basket_size} товаров; следующий заказ: {len(res.ground_truth)} товаров; "
        f"попаданий: **{len(res.hits)}**. Latency: {res.latency_ms:.1f} мс.",
        "",
    ]
    lines.append("| # | Товар | Скор | Попадание |")
    lines.append("|---|---|---|---|")
    hits = set(res.hits)
    for i, item in enumerate(res.items, start=1):
        mark = "✅" if item["id"] in hits else ""
        lines.append(f"| {i} | {item['name']} | {item['score_label']} | {mark} |")
    lines.append("")
    return lines


def build(tag: str) -> Path:
    bundle = load_or_build(tag)
    s = bundle.stats
    n = bundle.cfg.n_recommendations

    bench = _load_csv(f"benchmark_{tag}.csv")
    expl = _load_csv(f"explainers_{tag}.csv")
    k_sel = _load_csv(f"k_selection_{tag}.csv")
    cold = _load_csv(f"cold_start_{tag}.csv")
    extra = _load_csv(f"extra_metrics_{tag}.csv")
    sparsity = _load_csv(f"sparsity_{tag}.csv")

    basket = _basket_ids(bundle, DEMO_BASKET_NAMES)
    basket_names = [bundle.meta[i]["name"] for i in basket]
    dataset = _dataset_facts()

    out: list[str] = []
    out.append("# Результаты запусков и примеры работы")
    out.append("")
    out.append(f"Сформировано: {dt.datetime.now():%Y-%m-%d %H:%M} · тег прогона: `{tag}`")
    out.append("")
    out.append(
        "Этот файл собирается командой `python scripts/make_results_doc.py --tag "
        f"{tag}` из артефактов эксперимента и демо-бандла."
    )
    out.append("")
    out.append("---")
    out.append("")

    # ---------------- 1. Конфигурация ----------------
    out.append("## 1. Конфигурация прогона")
    out.append("")
    out.append("| Параметр | Значение |")
    out.append("|---|---|")
    out.append(f"| Пользователей в когорте | {s['users']:,} |".replace(",", " "))
    out.append(f"| Cold-start пользователей | {s['cold_users']:,} |".replace(",", " "))
    out.append(f"| Товаров в каталоге | {s['catalog']:,} |".replace(",", " "))
    out.append(f"| Разделов (departments) | {s['departments']} |")
    out.append(f"| Правил FP-Growth для A1/A2/A3 | {s['rules']:,} |".replace(",", " "))
    out.append(f"| Кластеров K-means | {s['clusters']} |")
    out.append(f"| Silhouette | {s['silhouette']} |")
    out.append(f"| Seed | {bundle.cfg.seed} |")
    out.append(f"| N рекомендаций | {n} |")
    out.append(f"| min_support / min_confidence / min_lift | {s['min_support']} / {s['min_confidence']} / {s['min_lift']} |")
    out.append(f"| max_candidates | {s['max_candidates']} |")
    out.append(f"| top_k_categories (A2) | {s['top_k_categories']} |")
    out.append(f"| Уровень транзакций | `{s['transaction_level']}` |")
    out.append("")
    out.append(
        "Split: `history` — все prior-заказы, кроме последнего; `val` — последний "
        "prior-заказ; `test` — заказ из `eval_set=train` (holdout)."
    )
    out.append("")
    if len(sparsity):
        row = sparsity.iloc[0]
        out.append(
            f"Разреженность: в среднем {row['history_items_mean']} товаров в истории "
            f"(медиана {row['history_items_p50']}), {row['target_items_mean']} товаров в целевом заказе."
        )
        out.append("")
    if dataset["users"]:
        out.append("### Исходный датасет (полный Instacart)")
        out.append("")
        out.append("| Файл | Строк | Сущностей |")
        out.append("|---|---|---|")
        out.append(f"| `orders.csv` | {dataset['orders']:,} заказов | {dataset['users']:,} пользователей |".replace(",", " "))
        out.append(f"| `order_products__prior.csv` | {dataset['prior_rows']:,} позиций | {dataset['prior_orders']:,} prior-заказов |".replace(",", " "))
        out.append(f"| `order_products__train.csv` | {dataset['train_rows']:,} позиций | {dataset['train_orders']:,} заказов `eval_set=train` |".replace(",", " "))
        out.append(f"| `products.csv` | {dataset['catalog']:,} товаров | {s['departments']} разделов |".replace(",", " "))
        out.append("")
        out.append(
            f"Когорта прогона `{tag}` — подвыборка {s['users']:,} пользователей из {dataset['users']:,} "
            "(фиксируется seed’ом).".replace(",", " ")
        )
        out.append("")

    # ---------------- 2. Алгоритмы ----------------
    out.append("---")
    out.append("")
    out.append("## 2. Алгоритмы")
    out.append("")
    groups = [
        ("pure", "Алгоритмы курса в чистом виде (собственная реализация, без mlxtend/sklearn)"),
        ("spec", "Архитектуры из спецификации"),
        ("mix", "Гибрид"),
        ("classic", "Дополнительные baseline (не из задания)"),
    ]
    alg_index = {a["id"]: a for a in ALGORITHMS}
    for kind, title in groups:
        items = [a for a in ALGORITHMS if a["kind"] == kind]
        if not items:
            continue
        out.append(f"### {title}")
        out.append("")
        for a in items:
            out.append(f"**{a['title']}** — {a['short']}")
            out.append("")
            out.append(f"- Идея: {a['about']}")
            out.append(f"- Формула: `{a['formula']}`")
            out.append("")
        out.append("")

    fpg_stats = getattr(bundle.classic.get("fpg_pure"), "stats", {}) if bundle.classic else {}
    one_r_stats = getattr(bundle.classic.get("one_r"), "stats", {}) if bundle.classic else {}
    if fpg_stats:
        out.append("### Собственный FP-Growth — параметры обучения")
        out.append("")
        out.append(
            f"- транзакций: {int(fpg_stats.get('transactions', 0))}, "
            f"универсум: {int(fpg_stats.get('universe', 0))}, "
            f"частых наборов: {int(fpg_stats.get('frequent_itemsets', 0))}, "
            f"правил: {int(fpg_stats.get('rules', 0))}, "
            f"уникальных консеквентов: {int(fpg_stats.get('cons_items', 0))}, "
            f"время обучения: {fpg_stats.get('fit_sec')} с."
        )
        out.append("")
    if one_r_stats:
        out.append("### Собственный 1R — параметры обучения")
        out.append("")
        out.append(
            f"- выбранный признак: `{one_r_stats.get('selected_feature')}`, "
            f"accuracy: {one_r_stats.get('accuracy')}, "
            f"классов: {int(one_r_stats.get('classes', 0))}, "
            f"правил: {int(one_r_stats.get('rules', 0))}, "
            f"время обучения: {one_r_stats.get('fit_sec')} с."
        )
        out.append("")
        model = bundle.classic.get("one_r")
        if model is not None and getattr(model, "rule", None) is not None:
            out.append("Одноуровневые правила 1R:")
            out.append("")
            for line in model.rules_text(max_rules=12):
                out.append(f"- `{line}`")
            out.append("")

    # ---------------- 3. Карта данных ----------------
    out.append("---")
    out.append("")
    out.append("## 3. Как устроен код: что откуда берётся")
    out.append("")
    out.append("### 3.1. Поток данных")
    out.append("")
    out.append("```")
    out.append("датасеты/*.csv")
    out.append("   |  src/data/loader.py            кэш -> artifacts/cache/*.parquet")
    out.append("   v")
    out.append("src/data/split.py                  history / val / test, cold-start")
    out.append("   |")
    out.append("   +-> src/data/features.py       признаки пользователей и корзины")
    out.append("   +-> src/models/cluster.py      K-means по признакам")
    out.append("   +-> src/models/nb.py           Binner + Naive Bayes")
    out.append("   +-> src/models/rules.py        FP-Growth (mlxtend) для A1/A2/A3")
    out.append("   +-> src/classic/fpgrowth.py    собственный FP-Growth")
    out.append("   |   src/classic/one_r.py       1R")
    out.append("   |   src/classic/recommenders.py popularity / Item-CF / User-CF / SVD")
    out.append("   v")
    out.append("src/arch/a1.py, a2.py, a3.py       архитектуры -> src/arch/base.ArchResult")
    out.append("src/baselines.py                   baseline/ablation -> ArchResult")
    out.append("   v")
    out.append("run_experiments.py                 -> reports/tables/*.csv, reports/report_<tag>.md,")
    out.append("                                      artifacts/rules_*.parquet, artifacts/kmeans_*.joblib,")
    out.append("                                      artifacts/topn_*.parquet, artifacts/run_meta_*.json")
    out.append("scripts/benchmark_all.py           -> reports/tables/benchmark_<tag>.csv")
    out.append("scripts/make_figures.py            -> reports/figures/*.png")
    out.append("src/demo/bundle.py                 -> artifacts/ui_bundle_<tag>.joblib")
    out.append("ui/server.py + ui/static/*         -> веб-интерфейс")
    out.append("```")
    out.append("")
    out.append("### 3.2. Файлы: роль, вход и выход")
    out.append("")
    out.append("| Файл | Что делает | Откуда читает | Что отдаёт |")
    out.append("|---|---|---|---|")
    rows = [
        ("src/config.py", "единая конфигурация прогона (seed, N, пороги, пути)", "env-переменные `RECSYS_*`, `artifacts/run_meta_<tag>.json`", "`Config` для всех модулей"),
        ("src/data/loader.py", "загрузка CSV Instacart с кэшем", "`датасеты/*.csv`", "DataFrame'ы products/orders/prior/train + `artifacts/cache/*.parquet`"),
        ("src/data/split.py", "единый temporal split и cold-start", "orders, prior, train из loader", "`SplitData`: users, history/val/test, транзакции"),
        ("src/data/features.py", "признаки пользователя и корзины", "split + products", "таблица признаков, `basket_feature_row`"),
        ("src/models/rules.py", "FP-Growth (mlxtend), фильтрация правил по кластеру", "транзакции split, `Config`", "`RuleSet`, кандидаты C(u), метрики правил"),
        ("src/models/cluster.py", "K-means по пользовательским признакам", "признаки пользователей", "`ClusterModel` + метки кластеров"),
        ("src/models/nb.py", "бинаризация и Naive Bayes (товары, категории)", "признаки, история пользователей", "`Binner`, `ItemNB`, `CategoryNB`"),
        ("src/models/explain.py", "суррогатные объяснители ID3 и 1R", "пара-датасет (пользователь, кандидат)", "`ExplainerReport` (fidelity, глубина, стабильность)"),
        ("src/arch/common.py", "популярность, item-info, пара-датасет, таймер", "split, products, binner, метрики правил", "`ItemInfo`, `PairDataset`, `top_by_popularity`"),
        ("src/arch/a1.py", "A1: правила + кластер + ID3", "split, правила, K-means, признаки", "`ArchResult` с top-N и объяснителями"),
        ("src/arch/a2.py", "A2: NB-категория + правила + 1R", "split, правила, K-means, признаки", "`ArchResult`"),
        ("src/arch/a3.py", "A3: правила + NB-ранжирование + ID3", "split, правила, K-means, признаки", "`ArchResult`"),
        ("src/classic/fpgrowth.py", "FP-Growth в чистом виде (FP-tree, правила)", "транзакции split, `Config`", "правила + рекомендации по корзине"),
        ("src/classic/one_r.py", "1R в чистом виде (одно правило)", "признаки, история, products", "правило «bin -> раздел» + рекомендации"),
        ("src/classic/recommenders.py", "Popularity, Item-CF, User-CF, SVD (baseline)", "история пользователей, products", "рекомендации по корзине"),
        ("src/classic/rank_fusion.py", "Reciprocal Rank Fusion", "два ранжирования", "объединённый top-N"),
        ("src/baselines.py", "baseline/ablation-ветки", "split, правила, NB", "`ArchResult`"),
        ("src/evaluation/metrics.py", "Precision/Recall/MAP/HitRate/Coverage", "рекомендации, целевые заказы", "строки метрик"),
        ("src/evaluation/extra.py", "пустые C(u), cold-start, разреженность", "кандидаты, split", "дополнительные метрики"),
        ("run_experiments.py", "единый эксперимент и сборка отчёта", "всё выше + `Config`", "`reports/tables/*.csv`, `reports/report_<tag>.md`, артефакты"),
        ("scripts/benchmark_all.py", "единый бенчмарк всех моделей", "split, `src/classic/*`, `artifacts/topn_<tag>.parquet`", "`reports/tables/benchmark_<tag>.csv`"),
        ("scripts/build_demo_bundle.py", "сборка демо-бандла", "артефакты + split + признаки", "`artifacts/ui_bundle_<tag>.joblib`"),
        ("scripts/make_figures.py", "графики для отчёта", "`reports/tables/*.csv`", "`reports/figures/fig_*.png`"),
        ("scripts/make_results_doc.py", "этот текстовый файл", "артефакты, таблицы, демо-бандл", "`docs/RESULTS.md`"),
        ("src/demo/bundle.py", "демо-бандл: модели и профили пользователей", "артефакты, `Config`", "`DemoBundle` (кэш в `artifacts/ui_bundle_<tag>.joblib`)"),
        ("src/demo/service.py", "онлайн-рекомендации для UI", "`DemoBundle`", "JSON-результаты: товары, причины, попадания"),
        ("ui/server.py", "HTTP-сервер и JSON API", "`DemoBundle`, `reports/tables/*.csv`", "HTTP-ответы"),
        ("ui/static/*", "интерфейс (HTML/CSS/JS)", "`/api/*`", "страница Демо/Сравнение"),
    ]
    for f, what, src, dst in rows:
        out.append(f"| `{f}` | {what} | {src} | {dst} |")
    out.append("")
    out.append("### 3.3. Артефакты и кто их читает")
    out.append("")
    out.append("| Артефакт | Кто пишет | Кто читает |")
    out.append("|---|---|---|")
    artifacts = [
        ("`artifacts/cache/*.parquet`", "`src/data/loader.py`", "`src/data/loader.py`, `split.py`"),
        ("`artifacts/rules_<tag>.parquet`", "`run_experiments.py`", "`src/demo/bundle.py`, `scripts/benchmark_all.py`"),
        ("`artifacts/kmeans_<tag>.joblib`", "`run_experiments.py`", "`src/demo/bundle.py`"),
        ("`artifacts/topn_<tag>.parquet`", "`run_experiments.py`", "`scripts/benchmark_all.py`"),
        ("`artifacts/run_meta_<tag>.json`", "`run_experiments.py`", "`src/demo/bundle.config_from_meta`, `scripts/*`"),
        ("`artifacts/ui_bundle_<tag>.joblib`", "`src/demo/bundle.py`", "`ui/server.py`"),
        ("`reports/tables/benchmark_<tag>.csv`", "`scripts/benchmark_all.py`", "`ui/server.py` (вкладка Сравнение)"),
        ("`reports/tables/*_metrics_<tag>.csv`", "`run_experiments.py`", "`ui/server.py`, `scripts/make_figures.py`"),
        ("`docs/RESULTS.md`", "`scripts/make_results_doc.py`", "человек (отчётность)"),
    ]
    for a, w, r in artifacts:
        out.append(f"| {a} | {w} | {r} |")
    out.append("")

    # ---------------- 4. Обучение ----------------
    fpg_stats = getattr(bundle.classic.get("fpg_pure"), "stats", {}) or {}
    one_r_stats = getattr(bundle.classic.get("one_r"), "stats", {}) or {}
    history_orders = sum(p.baskets for p in bundle.profiles.values())
    val_orders = sum(1 for p in bundle.profiles.values() if p.val_items)
    test_orders = sum(1 for p in bundle.profiles.values() if p.next_order)
    mask_sums = bundle.cluster_rule_mask.sum(axis=1).tolist() if len(bundle.cluster_rule_mask) else []
    item_cf = bundle.classic.get("item_cf")
    user_cf = bundle.classic.get("user_cf")
    svd = bundle.classic.get("svd")

    out.append("---")
    out.append("")
    out.append("## 4. Обучение моделей: на каких данных")
    out.append("")
    out.append(
        "Все модели обучаются **только на `history`** (prior-заказы пользователя без "
        "последнего). `val` (последний prior-заказ) используется лишь для подбора `k` "
        "K-means, `test` (заказ из `eval_set=train`) — только для метрик и подсветки "
        "попаданий. Объяснители обучаются на выходах самой модели, а не на истинных заказах."
    )
    out.append("")
    out.append("> **Важно про путаницу названий.** Файл `order_products__train.csv` — это")
    out.append("> **не** обучающая выборка для нас, хотя в исходном датасете Kaggle он так")
    out.append("> называется. У Kaggle «train» — это заказы с известным ответом (последний")
    out.append("> заказ пользователя), а «prior» — предыстория. В нашем проекте обучение")
    out.append("> идёт по `prior`, а «train»-файл нужен только для оценки.")
    out.append("")
    out.append("**Соответствие файлов датасета и ролей в проекте:**")
    out.append("")
    out.append("| Что | Откуда берётся | Роль |")
    out.append("|---|---|---|")
    out.append("| **Обучение** | `order_products__prior.csv` → `history` = все prior-заказы пользователя, кроме последнего | на этом обучаются все модели |")
    out.append("| `val` | последний prior-заказ | только подбор `k` K-means |")
    out.append("| `test` | `order_products__train.csv` (`eval_set == \"train\"`) | только метрики и подсветка попаданий |")
    out.append("| `eval_set == \"test\"` (75 000 пользователей без меток) | — | не используется |")
    out.append("")
    out.append("То есть `order_products__train.csv` нужен лишь чтобы отобрать пользователей")
    out.append("и взять из него «следующий заказ» как ground truth; ни один параметр модели")
    out.append("на нём не подбирается (в коде — `src/data/split.py`, `data[\"train\"]` идёт")
    out.append("только в `test_order`/`test_items`).")
    out.append("")
    out.append("### 4.1. Сколько данных видит обучение")
    out.append("")
    out.append("| Часть split | Что это | Объём в прогоне |")
    out.append("|---|---|---|")
    out.append(f"| `history` | все prior-заказы, кроме последнего | {_num(history_orders)} заказов |")
    out.append(f"| `val` | последний prior-заказ (только подбор k) | {_num(val_orders)} заказов |")
    out.append(f"| `test` | заказ из `eval_set=train` (только оценка) | {_num(test_orders)} заказов |")
    out.append(f"| cold-start | пользователи с минимальной историей | {_num(s['cold_users'])} пользователей |")
    out.append("")
    out.append(
        f"Пользовательских признаков: **{len(bundle.feature_columns)}** (все считаются по `history`), "
        f"после бинаризации — матрица `{_num(bundle.user_bins.shape[0])}×{bundle.user_bins.shape[1]}` "
        f"при `n_bins={bundle.cfg.n_bins}`."
    )
    out.append("")
    out.append("### 4.2. Что и на чём обучается")
    out.append("")
    out.append("| Модель / этап | Данные обучения | Результат в этом прогоне |")
    out.append("|---|---|---|")
    out.append(
        f"| Пользовательские признаки (`src/data/features.py`) | `history` | "
        f"{len(bundle.feature_columns)} признаков на {_num(len(bundle.users))} пользователей |"
    )
    out.append(
        "| Бинаризатор (`src/models/nb.py`) | признаки пользователей, квантильные границы | "
        f"{bundle.cfg.n_bins} бинов на признак |"
    )
    out.append(
        "| FP-Growth для A1/A2/A3 (`src/models/rules.py`) | транзакции «пользователь → товары истории» | "
        f"правил: {_num(s['rules'])}, universe {_num(len(bundle.rules.universe) or 1205)} товаров |"
    )
    out.append(
        "| Маска правил по кластеру для A1 | глобальные правила + транзакции каждого кластера | "
        + (", ".join(f"кластер {i}: {_num(v)}" for i, v in enumerate(mask_sums)) or "—")
        + " |"
    )
    out.append(
        f"| K-means (`src/models/cluster.py`) | {len(bundle.feature_columns)} признаков; `k` перебирается на `val` | "
        f"`k={bundle.cluster_model.k}`, silhouette {bundle.cluster_model.silhouette:.4f} |"
    )
    out.append(
        "| Item-NB для A3 (`src/models/nb.py`) | пары (пользователь, товар) с весами из истории | "
        f"товаров: {_num(len(bundle.nb_items))}, per-cluster NB: {sorted(bundle.nb_per_cluster)} |"
    )
    out.append(
        "| Category-NB для A2 (`src/models/nb.py`) | пары (пользователь, раздел) с весами из истории | "
        f"категорий: {len(bundle.category_ids)}, top-{bundle.cfg.top_k_categories} |"
    )
    out.append(
        "| Собственный FP-Growth (`src/classic/fpgrowth.py`) | транзакции истории, универсум популярных товаров | "
        f"наборов: {_num(int(fpg_stats.get('frequent_itemsets', 0)))} → "
        f"правил: {_num(int(fpg_stats.get('rules', 0)))}, {fpg_stats.get('fit_sec')} с |"
    )
    out.append(
        "| Собственный 1R (`src/classic/one_r.py`) | признаки + метка «доминирующий раздел истории» | "
        f"признак `{one_r_stats.get('selected_feature')}`, accuracy {one_r_stats.get('accuracy')}, "
        f"правил: {_num(int(one_r_stats.get('rules', 0)))} |"
    )
    out.append(
        "| Объяснители ID3/1R (`src/models/explain.py`) | пары (пользователь, кандидат), метка = «попал в top-N модели» | "
        f"ID3 глубина ≤{bundle.cfg.explainer_max_depth}, лист ≥{bundle.cfg.explainer_min_samples_leaf}, "
        f"до {_num(bundle.cfg.explainer_train_rows)} строк, bootstrap={bundle.cfg.stability_bootstrap} |"
    )
    out.append(
        "| Popularity (`src/classic/recommenders.py`) | частота товара в истории | "
        f"товаров в рейтинге: {_num(len(bundle.top_popular))} |"
    )
    out.append(
        "| Item-CF | бинарная матрица «пользователь × товар» из истории | "
        + (f"товаров: {_num(item_cf.items.shape[0])}, top-{item_cf.top_k} соседей |" if item_cf else "— |")
    )
    out.append(
        "| User-CF | корзины пользователей из истории | "
        + (f"пользователей: {_num(user_cf.users.shape[0])}, top-{user_cf.top_users} соседей |" if user_cf else "— |")
    )
    out.append(
        "| SVD | взвешенная матрица «пользователь × товар» из истории | "
        + (
            f"факторов: {svd.components.shape[0]}, товаров: {_num(svd.components.shape[1])} |"
            if svd
            else "— |"
        )
    )
    out.append("| Гибрид FP-Growth + 1R | не обучается (RRF) | объединение двух ранжирований |")
    out.append("| Cold-start | не обучается | popularity-fallback на `test` cold-пользователей |")
    out.append("")
    out.append("### 4.3. Порядок запуска")
    out.append("")
    out.append("1. Загрузка CSV → кэш `artifacts/cache/*.parquet`.")
    out.append("2. Построение split `history / val / test` и cold-start сегмента.")
    out.append("3. Признаки пользователей → бинаризация.")
    out.append("4. Майнинг глобальных правил FP-Growth по `history`.")
    out.append("5. Перебор `k` K-means на `val` (Precision@N).")
    out.append("6. Финальный K-means, Item-NB, Category-NB.")
    out.append("7. A1/A2/A3 по всем пользователям → top-N и объяснители.")
    out.append("8. Baseline/ablation и метрики на `val`/`test`, сохранение таблиц и артефактов.")
    out.append(
        "9. `scripts/benchmark_all.py` обучает собственные FP-Growth, 1R и baseline на `history` "
        "и добавляет их в единую таблицу."
    )
    out.append("")
    out.append(
        "Демо (`src/demo/bundle.py`) не переобучает архитектуры: читает сохранённые правила и K-means, "
        "строит признаки и NB по `history` для онлайн-скоринга корзины, обучает собственные FP-Growth/1R "
        "и baseline, кэширует всё в `artifacts/ui_bundle_<tag>.joblib`."
    )
    out.append("")

    # ---------------- 5. Метрики ----------------
    out.append("---")
    out.append("")
    out.append("## 5. Метрики рекомендаций")
    out.append("")
    if len(bench):
        cols = [
            "model",
            "kind",
            f"val_precision@{n}",
            f"val_recall@{n}",
            f"val_map@{n}",
            f"val_hit_rate@{n}",
            "val_coverage",
            f"test_precision@{n}",
            f"test_map@{n}",
            "latency_ms",
        ]
        cols = [c for c in cols if c in bench.columns]
        ordered = bench.sort_values(f"test_precision@{n}", ascending=False)
        out.append(_md_table(ordered, cols))
        out.append("")
        out.append(
            "`kind`: pure — алгоритмы курса; spec — архитектуры A1/A2/A3; "
            "mix — гибрид; classic — дополнительные baseline. "
            "Latency для A1/A2/A3 включает полный цикл обучения и объяснителей, "
            "для остальных — инференс по всем пользователям."
        )
    else:
        out.append("_benchmark не найден: запустите `scripts/benchmark_all.py`._")
    out.append("")

    # ---------------- 6. Объяснители ----------------
    out.append("## 6. Объяснители (A1/A2/A3)")
    out.append("")
    if len(expl):
        focus = expl[expl["model"].isin(["A1", "A2", "A3"])]
        cols = ["model", "explainer", "target", "fidelity", "mean_depth", "stability", "explanation_coverage", "n_rules"]
        cols = [c for c in cols if c in focus.columns]
        out.append(_md_table(focus, cols))
    else:
        out.append("_нет данных_")
    out.append("")

    # ---------------- 7. k ----------------
    out.append("## 7. Подбор k для K-means (валидация)")
    out.append("")
    out.append(_md_table(k_sel) if len(k_sel) else "_нет данных_")
    out.append("")

    # ---------------- 8. Cold-start ----------------
    out.append("## 8. Cold-start (popularity-fallback)")
    out.append("")
    out.append(_md_table(cold) if len(cold) else "_нет данных_")
    out.append("")

    # ---------------- 9. Доп. метрики ----------------
    out.append("## 9. Дополнительные метрики")
    out.append("")
    if len(extra):
        cols = ["model", "latency_ms", "per_user_ms", "empty_cu_share", "fallback_share", "cand_mean", "cand_p50", "cand_p90"]
        cols = [c for c in cols if c in extra.columns]
        focus = extra[extra["model"].isin(["A1", "A2", "A3", "baseline_popularity"])]
        out.append(_md_table(focus, cols))
    else:
        out.append("_нет данных_")
    out.append("")

    # ---------------- 10. Примеры: корзина ----------------
    out.append("---")
    out.append("")
    out.append("## 10. Примеры работы: корзина из 5 товаров")
    out.append("")
    out.append("Корзина: " + ", ".join(f"**{name}**" for name in basket_names) + ".")
    out.append("")
    for algorithm in ["fpg_pure", "one_r", "hybrid", "a1", "a2", "a3", "popularity", "item_cf", "user_cf", "svd"]:
        if algorithm not in alg_index:
            continue
        try:
            out.extend(_render_recommendations(bundle, algorithm, basket, n=5))
        except Exception as exc:  # noqa: BLE001 - в отчёт пишем ошибку, не падаем
            out.append(f"#### {alg_index[algorithm]['title']}")
            out.append("")
            out.append(f"_ошибка: {exc}_")
            out.append("")

    # ---------------- 11. Примеры: реальный пользователь ----------------
    out.append("---")
    out.append("")
    out.append("## 11. Примеры работы: реальный пользователь (с попаданиями)")
    out.append("")
    out.append(
        "Для каждого алгоритма автоматически подбирается пользователь, на котором "
        "алгоритм угадал хотя бы один товар следующего заказа (который модель не видела)."
    )
    out.append("")
    for algorithm in ["one_r", "fpg_pure", "hybrid", "a3", "item_cf"]:
        if algorithm not in alg_index:
            continue
        try:
            best = find_demo_user(bundle, algorithm, n=n)
        except ValueError as exc:
            out.append(f"#### {alg_index[algorithm]['title']}")
            out.append("")
            out.append(f"_не удалось подобрать пользователя: {exc}_")
            out.append("")
            continue
        block = _render_user_example(bundle, algorithm, best["user_id"], n=n)
        if block:
            out.extend(block)

    # ---------------- 12. Файлы ----------------
    out.append("---")
    out.append("")
    out.append("## 12. Где лежат артефакты")
    out.append("")
    out.append("| Файл | Содержание |")
    out.append("|---|---|")
    out.append("| `docs/RESULTS.md` | этот файл: результаты, примеры и карта данных |")
    out.append("| `reports/report_<tag>.md` | авто-отчёт эксперимента (таблицы) |")
    out.append("| `reports/tables/benchmark_<tag>.csv` | единый бенчмарк всех моделей |")
    out.append("| `reports/tables/{val,test}_metrics_<tag>.csv` | метрики A1/A2/A3 и baseline |")
    out.append("| `reports/tables/explainers_<tag>.csv` | fidelity/глубина/стабильность |")
    out.append("| `reports/tables/cold_start_<tag>.csv` | cold-start |")
    out.append("| `reports/tables/k_selection_<tag>.csv` | подбор k |")
    out.append("| `reports/figures/*.png` | фигуры отчёта и скриншоты UI |")
    out.append("| `artifacts/rules_<tag>.parquet` | правила FP-Growth для A1/A2/A3 |")
    out.append("| `artifacts/kmeans_<tag>.joblib` | K-means |")
    out.append("| `artifacts/topn_<tag>.parquet` | top-N рекомендации всех моделей |")
    out.append("| `artifacts/ui_bundle_<tag>.joblib` | демо-бандл для интерфейса |")
    out.append("")
    out.append("## 13. Как воспроизвести")
    out.append("")
    out.append("```powershell")
    out.append(".venv\\Scripts\\python.exe run_experiments.py --smoke")
    out.append(f".venv\\Scripts\\python.exe scripts\\benchmark_all.py --tag {tag}")
    out.append(f".venv\\Scripts\\python.exe scripts\\make_figures.py --tag {tag}")
    out.append(f".venv\\Scripts\\python.exe scripts\\make_results_doc.py --tag {tag}")
    out.append(f".venv\\Scripts\\python.exe ui\\server.py --tag {tag} --port 8000 --open")
    out.append("```")
    out.append("")

    DOCS.mkdir(parents=True, exist_ok=True)
    path = DOCS / "RESULTS.md"
    path.write_text("\n".join(out), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="smoke")
    args = parser.parse_args()
    path = build(args.tag)
    print("saved", path)


if __name__ == "__main__":
    main()
