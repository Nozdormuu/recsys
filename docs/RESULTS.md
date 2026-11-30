# Результаты запусков и примеры работы

Сформировано: 2026-11-30 20:09 · тег прогона: `n20000_s01`

Этот файл собирается командой `python scripts/make_results_doc.py --tag n20000_s01` из артефактов эксперимента и демо-бандла.

---

## 1. Конфигурация прогона

| Параметр | Значение |
|---|---|
| Пользователей в когорте | 20 000 |
| Cold-start пользователей | 1 000 |
| Товаров в каталоге | 49 688 |
| Разделов (departments) | 21 |
| Правил FP-Growth для A1/A2/A3 | 147 714 |
| Кластеров K-means | 7 |
| Silhouette | 0.0597 |
| Seed | 42 |
| N рекомендаций | 10 |
| min_support / min_confidence / min_lift | 0.01 / 0.05 / 1.0 |
| max_candidates | 200 |
| top_k_categories (A2) | 5 |
| Уровень транзакций | `user` |

Split: `history` — все prior-заказы, кроме последнего; `val` — последний prior-заказ; `test` — заказ из `eval_set=train` (holdout).

Разреженность: в среднем 60.43 товаров в истории (медиана 43.0), 10.34 товаров в целевом заказе.

### Исходный датасет (полный Instacart)

| Файл | Строк | Сущностей |
|---|---|---|
| `orders.csv` | 3 421 083 заказов | 206 209 пользователей |
| `order_products__prior.csv` | 32 434 489 позиций | 3 214 874 prior-заказов |
| `order_products__train.csv` | 1 384 617 позиций | 131 209 заказов `eval_set=train` |
| `products.csv` | 49 688 товаров | 21 разделов |

Когорта прогона `n20000_s01` — подвыборка 20 000 пользователей из 206 209 (фиксируется seed’ом).

---

## 2. Алгоритмы

### Алгоритмы курса в чистом виде (собственная реализация, без mlxtend/sklearn)

**FP-Growth (чистая реализация)** — Своё FP-tree и ассоциативные правила

- Идея: Алгоритм прошлого семестра в чистом виде: собственная реализация FP-tree и майнинга частых наборов, без сторонних библиотек. Рекомендации — товары из консеквентов применимых правил, отсортированные по lift.
- Формула: `X→Y: support, confidence, lift; C(u) = cons(X→Y), X ⊆ basket`

**1R (чистая реализация)** — Одно правило по одному признаку

- Идея: Алгоритм прошлого семестра в чистом виде: 1R выбирает один пользовательский признак и строит одноуровневые правила «bin → доминирующий раздел». Рекомендации — популярные товары предсказанного раздела.
- Формула: `выбрать признак с min(error); «если признак = bin → раздел»`


### Архитектуры из спецификации

**A1 — правила + кластер** — FP-Growth + K-means + lift правил

- Идея: Контрольная архитектура: глобальные правила, отфильтрованные по поддержке в кластере пользователя; финально ранжирует lift/confidence правил, ID3 объясняет.
- Формула: `C(u) = cons(X→Y), X ⊆ history, поддержка в кластере c(u)`

**A2 — категория NB + правила** — Naive Bayes по категориям фильтрует правила

- Идея: Experimental/reference: NB предсказывает top-K категорий, правила жёстко фильтруются по ним, финально решает lift; 1R объясняет выбор категории.
- Формула: `P(dept | признаки, cluster) → top-K → lift правил`

**A3 — правила + NB-ранжирование** — FP-Growth кандидаты, NB ранжирует, ID3 объясняет

- Идея: Целевая архитектура: FP-Growth только генерирует C(u), K-means даёт контекст, Naive Bayes — единственный финальный ранжировщик, ID3 объясняет ранжирование.
- Формула: `P(item | bins(user), cluster) внутри C(u)`


### Гибрид

**Гибрид FP-Growth + 1R** — RRF: правила + одно правило

- Идея: Объединение двух алгоритмов курса через Reciprocal Rank Fusion: ассоциативные правила (FP-Growth) и категорийное правило (1R).
- Формула: `score = Σ_m 1/(60 + rank_m(item))`


### Дополнительные baseline (не из задания)

**Популярность** — Топ самых покупаемых товаров (baseline)

- Идея: Не персонализирован. Базовая линия, с которой сравнивают все остальные модели.
- Формула: `score(i) = users_with_i / N_users`

**Item-based CF** — Доп. baseline: похожие товары

- Идея: Дополнительный baseline (не из задания): коллаборативная фильтрация по товарам. Оставлен для сравнения с алгоритмами курса.
- Формула: `score(j) = Σ_{i∈basket} cos(i, j), cos = (i·j)/(‖i‖‖j‖)`

**User-based CF** — Доп. baseline: похожие пользователи

- Идея: Дополнительный baseline (не из задания): коллаборативная фильтрация по пользователям.
- Формула: `score(j) = Σ_{v∈Neighbors} sim(v, basket)·[j∈v]`

**SVD (латентные факторы)** — Доп. baseline: скрытые факторы

- Идея: Дополнительный baseline (не из задания): усечённое SVD матрицы покупок.
- Формула: `X ≈ U·Σ·Vᵀ, score = V·(Vᵀ·basket)`


### Собственный FP-Growth — параметры обучения

- транзакций: 20000, универсум: 2000, частых наборов: 32446, правил: 147714, уникальных консеквентов: 381, время обучения: 42.66 с.

### Собственный 1R — параметры обучения

- выбранный признак: `dept_share_4`, accuracy: 0.6518, классов: 20, правил: 5, время обучения: 11.03 с.

Одноуровневые правила 1R:

- `если dept_share_4 = 0 → beverages`
- `если dept_share_4 = 1 → dairy eggs`
- `если dept_share_4 = 2 → produce`
- `если dept_share_4 = 3 → produce`
- `если dept_share_4 = 4 → produce`

---

## 3. Как устроен код: что откуда берётся

### 3.1. Поток данных

```
датасеты/*.csv
   |  src/data/loader.py            кэш -> artifacts/cache/*.parquet
   v
src/data/split.py                  history / val / test, cold-start
   |
   +-> src/data/features.py       признаки пользователей и корзины
   +-> src/models/cluster.py      K-means по признакам
   +-> src/models/nb.py           Binner + Naive Bayes
   +-> src/models/rules.py        FP-Growth (mlxtend) для A1/A2/A3
   +-> src/classic/fpgrowth.py    собственный FP-Growth
   |   src/classic/one_r.py       1R
   |   src/classic/recommenders.py popularity / Item-CF / User-CF / SVD
   v
src/arch/a1.py, a2.py, a3.py       архитектуры -> src/arch/base.ArchResult
src/baselines.py                   baseline/ablation -> ArchResult
   v
run_experiments.py                 -> reports/tables/*.csv, reports/report_<tag>.md,
                                      artifacts/rules_*.parquet, artifacts/kmeans_*.joblib,
                                      artifacts/topn_*.parquet, artifacts/run_meta_*.json
scripts/benchmark_all.py           -> reports/tables/benchmark_<tag>.csv
scripts/make_figures.py            -> reports/figures/*.png
src/demo/bundle.py                 -> artifacts/ui_bundle_<tag>.joblib
ui/server.py + ui/static/*         -> веб-интерфейс
```

### 3.2. Файлы: роль, вход и выход

| Файл | Что делает | Откуда читает | Что отдаёт |
|---|---|---|---|
| `src/config.py` | единая конфигурация прогона (seed, N, пороги, пути) | env-переменные `RECSYS_*`, `artifacts/run_meta_<tag>.json` | `Config` для всех модулей |
| `src/data/loader.py` | загрузка CSV Instacart с кэшем | `датасеты/*.csv` | DataFrame'ы products/orders/prior/train + `artifacts/cache/*.parquet` |
| `src/data/split.py` | единый temporal split и cold-start | orders, prior, train из loader | `SplitData`: users, history/val/test, транзакции |
| `src/data/features.py` | признаки пользователя и корзины | split + products | таблица признаков, `basket_feature_row` |
| `src/models/rules.py` | FP-Growth (mlxtend), фильтрация правил по кластеру | транзакции split, `Config` | `RuleSet`, кандидаты C(u), метрики правил |
| `src/models/cluster.py` | K-means по пользовательским признакам | признаки пользователей | `ClusterModel` + метки кластеров |
| `src/models/nb.py` | бинаризация и Naive Bayes (товары, категории) | признаки, история пользователей | `Binner`, `ItemNB`, `CategoryNB` |
| `src/models/explain.py` | суррогатные объяснители ID3 и 1R | пара-датасет (пользователь, кандидат) | `ExplainerReport` (fidelity, глубина, стабильность) |
| `src/arch/common.py` | популярность, item-info, пара-датасет, таймер | split, products, binner, метрики правил | `ItemInfo`, `PairDataset`, `top_by_popularity` |
| `src/arch/a1.py` | A1: правила + кластер + ID3 | split, правила, K-means, признаки | `ArchResult` с top-N и объяснителями |
| `src/arch/a2.py` | A2: NB-категория + правила + 1R | split, правила, K-means, признаки | `ArchResult` |
| `src/arch/a3.py` | A3: правила + NB-ранжирование + ID3 | split, правила, K-means, признаки | `ArchResult` |
| `src/classic/fpgrowth.py` | FP-Growth в чистом виде (FP-tree, правила) | транзакции split, `Config` | правила + рекомендации по корзине |
| `src/classic/one_r.py` | 1R в чистом виде (одно правило) | признаки, история, products | правило «bin -> раздел» + рекомендации |
| `src/classic/recommenders.py` | Popularity, Item-CF, User-CF, SVD (baseline) | история пользователей, products | рекомендации по корзине |
| `src/classic/rank_fusion.py` | Reciprocal Rank Fusion | два ранжирования | объединённый top-N |
| `src/baselines.py` | baseline/ablation-ветки | split, правила, NB | `ArchResult` |
| `src/evaluation/metrics.py` | Precision/Recall/MAP/HitRate/Coverage | рекомендации, целевые заказы | строки метрик |
| `src/evaluation/extra.py` | пустые C(u), cold-start, разреженность | кандидаты, split | дополнительные метрики |
| `run_experiments.py` | единый эксперимент и сборка отчёта | всё выше + `Config` | `reports/tables/*.csv`, `reports/report_<tag>.md`, артефакты |
| `scripts/benchmark_all.py` | единый бенчмарк всех моделей | split, `src/classic/*`, `artifacts/topn_<tag>.parquet` | `reports/tables/benchmark_<tag>.csv` |
| `scripts/build_demo_bundle.py` | сборка демо-бандла | артефакты + split + признаки | `artifacts/ui_bundle_<tag>.joblib` |
| `scripts/make_figures.py` | графики для отчёта | `reports/tables/*.csv` | `reports/figures/fig_*.png` |
| `scripts/make_results_doc.py` | этот текстовый файл | артефакты, таблицы, демо-бандл | `docs/RESULTS.md` |
| `src/demo/bundle.py` | демо-бандл: модели и профили пользователей | артефакты, `Config` | `DemoBundle` (кэш в `artifacts/ui_bundle_<tag>.joblib`) |
| `src/demo/service.py` | онлайн-рекомендации для UI | `DemoBundle` | JSON-результаты: товары, причины, попадания |
| `ui/server.py` | HTTP-сервер и JSON API | `DemoBundle`, `reports/tables/*.csv` | HTTP-ответы |
| `ui/static/*` | интерфейс (HTML/CSS/JS) | `/api/*` | страница Демо/Сравнение |

### 3.3. Артефакты и кто их читает

| Артефакт | Кто пишет | Кто читает |
|---|---|---|
| `artifacts/cache/*.parquet` | `src/data/loader.py` | `src/data/loader.py`, `split.py` |
| `artifacts/rules_<tag>.parquet` | `run_experiments.py` | `src/demo/bundle.py`, `scripts/benchmark_all.py` |
| `artifacts/kmeans_<tag>.joblib` | `run_experiments.py` | `src/demo/bundle.py` |
| `artifacts/topn_<tag>.parquet` | `run_experiments.py` | `scripts/benchmark_all.py` |
| `artifacts/run_meta_<tag>.json` | `run_experiments.py` | `src/demo/bundle.config_from_meta`, `scripts/*` |
| `artifacts/ui_bundle_<tag>.joblib` | `src/demo/bundle.py` | `ui/server.py` |
| `reports/tables/benchmark_<tag>.csv` | `scripts/benchmark_all.py` | `ui/server.py` (вкладка Сравнение) |
| `reports/tables/*_metrics_<tag>.csv` | `run_experiments.py` | `ui/server.py`, `scripts/make_figures.py` |
| `docs/RESULTS.md` | `scripts/make_results_doc.py` | человек (отчётность) |

---

## 4. Обучение моделей: на каких данных

Все модели обучаются **только на `history`** (prior-заказы пользователя без последнего). `val` (последний prior-заказ) используется лишь для подбора `k` K-means, `test` (заказ из `eval_set=train`) — только для метрик и подсветки попаданий. Объяснители обучаются на выходах самой модели, а не на истинных заказах.

> **Важно про путаницу названий.** Файл `order_products__train.csv` — это
> **не** обучающая выборка для нас, хотя в исходном датасете Kaggle он так
> называется. У Kaggle «train» — это заказы с известным ответом (последний
> заказ пользователя), а «prior» — предыстория. В нашем проекте обучение
> идёт по `prior`, а «train»-файл нужен только для оценки.

**Соответствие файлов датасета и ролей в проекте:**

| Что | Откуда берётся | Роль |
|---|---|---|
| **Обучение** | `order_products__prior.csv` → `history` = все prior-заказы пользователя, кроме последнего | на этом обучаются все модели |
| `val` | последний prior-заказ | только подбор `k` K-means |
| `test` | `order_products__train.csv` (`eval_set == "train"`) | только метрики и подсветка попаданий |
| `eval_set == "test"` (75 000 пользователей без меток) | — | не используется |

То есть `order_products__train.csv` нужен лишь чтобы отобрать пользователей
и взять из него «следующий заказ» как ground truth; ни один параметр модели
на нём не подбирается (в коде — `src/data/split.py`, `data["train"]` идёт
только в `test_order`/`test_items`).

### 4.1. Сколько данных видит обучение

| Часть split | Что это | Объём в прогоне |
|---|---|---|
| `history` | все prior-заказы, кроме последнего | 290 442 заказов |
| `val` | последний prior-заказ (только подбор k) | 20 000 заказов |
| `test` | заказ из `eval_set=train` (только оценка) | 20 000 заказов |
| cold-start | пользователи с минимальной историей | 1 000 пользователей |

Пользовательских признаков: **35** (все считаются по `history`), после бинаризации — матрица `20 000×35` при `n_bins=5`.

### 4.2. Что и на чём обучается

| Модель / этап | Данные обучения | Результат в этом прогоне |
|---|---|---|
| Пользовательские признаки (`src/data/features.py`) | `history` | 35 признаков на 20 000 пользователей |
| Бинаризатор (`src/models/nb.py`) | признаки пользователей, квантильные границы | 5 бинов на признак |
| FP-Growth для A1/A2/A3 (`src/models/rules.py`) | транзакции «пользователь → товары истории» | правил: 147 714, universe 1 065 товаров |
| Маска правил по кластеру для A1 | глобальные правила + транзакции каждого кластера | кластер 0: 86 881, кластер 1: 132 746, кластер 2: 43, кластер 3: 95, кластер 4: 147 708, кластер 5: 1 250, кластер 6: 148 |
| K-means (`src/models/cluster.py`) | 35 признаков; `k` перебирается на `val` | `k=7`, silhouette 0.0597 |
| Item-NB для A3 (`src/models/nb.py`) | пары (пользователь, товар) с весами из истории | товаров: 1 500, per-cluster NB: [0, 1, 2, 3, 4, 5] |
| Category-NB для A2 (`src/models/nb.py`) | пары (пользователь, раздел) с весами из истории | категорий: 21, top-5 |
| Собственный FP-Growth (`src/classic/fpgrowth.py`) | транзакции истории, универсум популярных товаров | наборов: 32 446 → правил: 147 714, 42.66 с |
| Собственный 1R (`src/classic/one_r.py`) | признаки + метка «доминирующий раздел истории» | признак `dept_share_4`, accuracy 0.6518, правил: 5 |
| Объяснители ID3/1R (`src/models/explain.py`) | пары (пользователь, кандидат), метка = «попал в top-N модели» | ID3 глубина ≤4, лист ≥50, до 120 000 строк, bootstrap=5 |
| Popularity (`src/classic/recommenders.py`) | частота товара в истории | товаров в рейтинге: 49 688 |
| Item-CF | бинарная матрица «пользователь × товар» из истории | товаров: 4 000, top-60 соседей |
| User-CF | корзины пользователей из истории | пользователей: 20 000, top-40 соседей |
| SVD | взвешенная матрица «пользователь × товар» из истории | факторов: 64, товаров: 20 000 |
| Гибрид FP-Growth + 1R | не обучается (RRF) | объединение двух ранжирований |
| Cold-start | не обучается | popularity-fallback на `test` cold-пользователей |

### 4.3. Порядок запуска

1. Загрузка CSV → кэш `artifacts/cache/*.parquet`.
2. Построение split `history / val / test` и cold-start сегмента.
3. Признаки пользователей → бинаризация.
4. Майнинг глобальных правил FP-Growth по `history`.
5. Перебор `k` K-means на `val` (Precision@N).
6. Финальный K-means, Item-NB, Category-NB.
7. A1/A2/A3 по всем пользователям → top-N и объяснители.
8. Baseline/ablation и метрики на `val`/`test`, сохранение таблиц и артефактов.
9. `scripts/benchmark_all.py` обучает собственные FP-Growth, 1R и baseline на `history` и добавляет их в единую таблицу.

Демо (`src/demo/bundle.py`) не переобучает архитектуры: читает сохранённые правила и K-means, строит признаки и NB по `history` для онлайн-скоринга корзины, обучает собственные FP-Growth/1R и baseline, кэширует всё в `artifacts/ui_bundle_<tag>.joblib`.

---

## 5. Метрики рекомендаций

| model | kind | val_precision@10 | val_recall@10 | val_map@10 | val_hit_rate@10 | val_coverage | test_precision@10 | test_map@10 | latency_ms |
|---|---|---|---|---|---|---|---|---|---|
| user_cf | classic | 0.02226 | 0.01671 | 0.00923 | 0.12825 | 0.03651 | 0.02724 | 0.01125 | 124081.2 |
| item_cf | classic | 0.01994 | 0.01983 | 0.01024 | 0.16120 | 0.02594 | 0.02336 | 0.01245 | 56252.3 |
| popularity | classic | 0.01748 | 0.01687 | 0.00834 | 0.14395 | 0.00099 | 0.02098 | 0.01027 | 432.2 |
| A3 | spec | 0.01613 | 0.01609 | 0.00770 | 0.13225 | 0.00712 | 0.01967 | 0.00944 | 104138.4 |
| A1 | spec | 0.01559 | 0.01352 | 0.00610 | 0.11920 | 0.00400 | 0.01894 | 0.00772 | 410045.6 |
| fpg_pure | pure | 0.01308 | 0.01212 | 0.00499 | 0.10960 | 0.00364 | 0.01587 | 0.00636 | 1359552.6 |
| one_r | pure | 0.01334 | 0.01300 | 0.00629 | 0.11015 | 0.00179 | 0.01575 | 0.00745 | 1404995.7 |
| hybrid | mix | 0.01296 | 0.01237 | 0.00612 | 0.11065 | 0.00388 | 0.01570 | 0.00755 | 2764548.2 |
| svd | classic | 0.01283 | 0.01271 | 0.00609 | 0.11250 | 0.00908 | 0.01499 | 0.00726 | 33840.8 |
| A2 | spec | 0.01153 | 0.01062 | 0.00468 | 0.09590 | 0.00543 | 0.01430 | 0.00615 | 554923.1 |

`kind`: pure — алгоритмы курса; spec — архитектуры A1/A2/A3; mix — гибрид; classic — дополнительные baseline. Latency для A1/A2/A3 включает полный цикл обучения и объяснителей, для остальных — инференс по всем пользователям.

## 6. Объяснители (A1/A2/A3)

| model | explainer | target | fidelity | mean_depth | stability | explanation_coverage | n_rules |
|---|---|---|---|---|---|---|---|
| A1 | ID3 | top-N правил (A1) | 0.88013 | 3.88920 | 0.93634 | 1.00000 | 365 |
| A1 | 1R (ablation) | top-N правил (A1) | 0.85075 | 1.00000 | 1.00000 | 1.00000 | 6 |
| A2 | 1R | NB-категория (A2) | 0.45825 | 1.00000 | 1.00000 | 1.00000 | 5 |
| A2 | ID3 (ablation) | NB-категория (A2) | 0.64885 | 3.58420 | 0.83889 | 1.00000 | 208 |
| A2 | ID3 (pair ablation) | top-N правил после категорийного фильтра (A2) | 0.78540 | 3.91580 | nan | 1.00000 | 215 |
| A3 | ID3 | NB-ранжирование (A3) | 0.85862 | 3.90960 | 0.96055 | 1.00000 | 469 |
| A3 | 1R (ablation) | NB-ранжирование (A3) | 0.84753 | 1.00000 | 1.00000 | 1.00000 | 6 |

## 7. Подбор k для K-means (валидация)

| k | precision@10_val | silhouette | ms |
|---|---|---|---|
| 3.00000 | 0.01425 | 0.06070 | 12450.70000 |
| 4.00000 | 0.01432 | 0.06510 | 12912.20000 |
| 5.00000 | 0.01518 | 0.05030 | 13335.00000 |
| 6.00000 | 0.01532 | 0.05430 | 13512.80000 |
| 7.00000 | 0.01538 | 0.05970 | 12853.30000 |
| 8.00000 | 0.01512 | 0.05850 | 13389.30000 |
| 9.00000 | 0.01498 | 0.06290 | 14185.50000 |

## 8. Cold-start (popularity-fallback)

| model | precision@10 | recall@10 | map@10 | hit_rate@10 | coverage | n_users |
|---|---|---|---|---|---|---|
| popularity_fallback [cold-start] | 0.06780 | 0.06993 | 0.04159 | 0.42700 | 0.00020 | 1000 |

## 9. Дополнительные метрики

| model | latency_ms | per_user_ms | empty_cu_share | fallback_share | cand_mean | cand_p50 | cand_p90 |
|---|---|---|---|---|---|---|---|
| A1 | 410045.6 | 20.5 | 0.00000 | 0.08690 | 135.2 | 200.0 | 200.0 |
| A2 | 554923.1 | 27.7 | 0.00000 | 0.09120 | 141.9 | 190.0 | 200.0 |
| A3 | 104138.4 | 5.2 | 0.03350 | 0.03350 | 170.5 | 200.0 | 200.0 |
| baseline_popularity | 168227.9 | 8.4 | 0.00000 | 0.00000 | 200.0 | 200.0 | 200.0 |

---

## 10. Примеры работы: корзина из 5 товаров

Корзина: **Banana**, **Organic Strawberries**, **Bag of Organic Bananas**, **Organic Baby Spinach**, **Large Lemon**.

#### FP-Growth (чистая реализация)

Кандидатов в пуле: **381**, latency: **42.7 мс**.

- Своя реализация FP-Growth: 32446 частых наборов → 147714 правил (Python, без mlxtend).

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Vanilla Extract | pantry | lift 4.15 | Organic Baby Spinach, Large Lemon → товар (lift 4.15, conf 0.14, supp 0.012) |
| 2 | Organic Leek | produce | lift 4.12 | Organic Baby Spinach, Large Lemon → товар (lift 4.12, conf 0.17, supp 0.014) |
| 3 | Feta Cheese Crumbles | dairy eggs | lift 4.07 | Organic Baby Spinach, Large Lemon → товар (lift 4.07, conf 0.26, supp 0.022) |
| 4 | Organic Dill | produce | lift 4.02 | Organic Baby Spinach, Large Lemon → товар (lift 4.02, conf 0.15, supp 0.013) |
| 5 | No Salt Added Black Beans | canned goods | lift 4.02 | Organic Baby Spinach, Large Lemon → товар (lift 4.02, conf 0.20, supp 0.017) |

#### 1R (чистая реализация)

Кандидатов в пуле: **1684**, latency: **62.6 мс**.

- 1R выбрал признак: доля раздела «produce» (accuracy 0.652); если доля раздела «produce» = 4 → раздел «produce».

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Hass Avocado | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 2 | Organic Avocado | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 3 | Limes | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 4 | Organic Raspberries | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |
| 5 | Strawberries | produce | 1R: produce | 1R: если доля раздела «produce» = 4 → раздел «produce», товар популярен в разделе |

#### Гибрид FP-Growth + 1R

Кандидатов в пуле: **381**, latency: **59.8 мс**.

- RRF объединяет FP-Growth и 1R (вес 1R = 0.8).

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Red Onion | produce | RRF 0.0215 | Гибрид: FP-Growth + 1R (RRF) |
| 2 | Organic Vanilla Extract | pantry | RRF 0.0164 | Гибрид: FP-Growth + 1R (RRF) |
| 3 | Organic Leek | produce | RRF 0.0161 | Гибрид: FP-Growth + 1R (RRF) |
| 4 | Feta Cheese Crumbles | dairy eggs | RRF 0.0159 | Гибрид: FP-Growth + 1R (RRF) |
| 5 | Organic Dill | produce | RRF 0.0156 | Гибрид: FP-Growth + 1R (RRF) |

#### A1 — правила + кластер

Кандидатов в пуле: **94**, latency: **14.5 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Garlic | produce | lift 3.34 | Organic Baby Spinach, Large Lemon → товар (lift 3.34, conf 0.55) |
| 2 | Shallot | produce | lift 3.06 | Large Lemon → товар (lift 3.06, conf 0.12) |
| 3 | Yellow Onions | produce | lift 2.95 | Large Lemon → товар (lift 2.95, conf 0.18) |
| 4 | Limes | produce | lift 2.95 | Large Lemon → товар (lift 2.95, conf 0.18) |
| 5 | Cucumber Kirby | produce | lift 2.77 | Banana, Large Lemon → товар (lift 2.77, conf 0.38) |

#### A2 — категория NB + правила

Кандидатов в пуле: **167**, latency: **62.2 мс**.

- NB-категории (top-K): alcohol, produce, household

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Organic Leek | produce | lift 4.12 | Правило: Organic Baby Spinach, Large Lemon → товар (lift 4.12, conf 0.17) |
| 2 | Organic Dill | produce | lift 4.02 | Правило: Organic Baby Spinach, Large Lemon → товар (lift 4.02, conf 0.15) |
| 3 | Organic Yellow Peaches | produce | lift 3.92 | Правило: Bag of Organic Bananas, Organic Strawberries → товар (lift 3.92, conf 0.15) |
| 4 | Organic Nectarine | produce | lift 3.90 | Правило: Bag of Organic Bananas, Organic Strawberries → товар (lift 3.90, conf 0.10) |
| 5 | Organic Garnet Sweet Potato (Yam) | produce | lift 3.90 | Правило: Organic Baby Spinach, Large Lemon → товар (lift 3.90, conf 0.32) |

#### A3 — правила + NB-ранжирование

Кандидатов в пуле: **200**, latency: **21.1 мс**.

- NB ранжирует только кандидатов C(u); шкала — относительный скор NB внутри C(u).

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Raspberries | produce | скор 1.00 | NB-скор 1.00 · правило Large Lemon (lift 3.32) |
| 2 | Organic Blueberries | produce | скор 0.87 | NB-скор 0.87 · правило Organic Strawberries (lift 3.23) |
| 3 | Strawberries | produce | скор 0.85 | NB-скор 0.85 · правило Large Lemon (lift 3.35) |
| 4 | Organic Avocado | produce | скор 0.83 | NB-скор 0.83 · правило Large Lemon (lift 3.26) |
| 5 | Organic Hass Avocado | produce | скор 0.80 | NB-скор 0.80 · правило Large Lemon (lift 3.29) |

#### Популярность

Кандидатов в пуле: **49688**, latency: **19.0 мс**.

- Popularity не персонализирован — это базовая линия.

| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Limes | produce | 20.7% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 2 | Organic Avocado | produce | 19.8% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 3 | Organic Hass Avocado | produce | 19.4% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 4 | Strawberries | produce | 19.1% покупателей | Один из самых покупаемых товаров раздела «produce» |
| 5 | Organic Blueberries | produce | 16.7% покупателей | Один из самых покупаемых товаров раздела «produce» |

#### Item-based CF

Кандидатов в пуле: **49688**, latency: **20.9 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Limes | produce | близость 2.049 | Часто покупают вместе с: Large Lemon, Organic Baby Spinach |
| 2 | Organic Hass Avocado | produce | близость 1.989 | Часто покупают вместе с: Organic Strawberries, Bag of Organic Bananas |
| 3 | Organic Garlic | produce | близость 1.988 | Часто покупают вместе с: Organic Baby Spinach, Organic Strawberries |
| 4 | Organic Avocado | produce | близость 1.939 | Часто покупают вместе с: Organic Baby Spinach, Banana |
| 5 | Organic Yellow Onion | produce | близость 1.892 | Часто покупают вместе с: Organic Baby Spinach, Organic Strawberries |

#### User-based CF

Кандидатов в пуле: **49688**, latency: **26.1 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Raspberries | produce | сходство 0.281 | Покупали пользователи со схожими корзинами |
| 2 | Organic Blueberries | produce | сходство 0.219 | Покупали пользователи со схожими корзинами |
| 3 | Frozen Organic Blueberries | produce | сходство 0.193 | Покупали пользователи со схожими корзинами |
| 4 | Blackberries | produce | сходство 0.158 | Покупали пользователи со схожими корзинами |
| 5 | Grated Parmesan | dairy eggs | сходство 0.155 | Покупали пользователи со схожими корзинами |

#### SVD (латентные факторы)

Кандидатов в пуле: **49688**, latency: **18.7 мс**.


| # | Товар | Раздел | Скор | Причина |
|---|---|---|---|---|
| 1 | Spring Water | beverages | фактор 0.018 | Близок к вашей корзине в латентном пространстве |
| 2 | Broccoli Crown | produce | фактор 0.017 | Близок к вашей корзине в латентном пространстве |
| 3 | Small Hass Avocado | produce | фактор 0.016 | Близок к вашей корзине в латентном пространстве |
| 4 | Organic Ginger Root | produce | фактор 0.014 | Близок к вашей корзине в латентном пространстве |
| 5 | Vanilla Almond Breeze Almond Milk | dairy eggs | фактор 0.013 | Близок к вашей корзине в латентном пространстве |

---

## 11. Примеры работы: реальный пользователь (с попаданиями)

Для каждого алгоритма автоматически подбирается пользователь, на котором алгоритм угадал хотя бы один товар следующего заказа (который модель не видела).

#### 1R (чистая реализация) — пользователь #107594

История: 41 товаров; следующий заказ: 37 товаров; попаданий: **4**. Latency: 58.9 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Banana | 1R: produce |  |
| 2 | Organic Strawberries | 1R: produce | ✅ |
| 3 | Organic Baby Spinach | 1R: produce | ✅ |
| 4 | Organic Hass Avocado | 1R: produce |  |
| 5 | Organic Avocado | 1R: produce |  |
| 6 | Large Lemon | 1R: produce | ✅ |
| 7 | Limes | 1R: produce | ✅ |
| 8 | Organic Raspberries | 1R: produce |  |
| 9 | Strawberries | 1R: produce |  |
| 10 | Organic Yellow Onion | 1R: produce |  |

#### FP-Growth (чистая реализация) — пользователь #107594

История: 41 товаров; следующий заказ: 37 товаров; попаданий: **3**. Latency: 38.2 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Organic Baby Arugula | lift 5.56 |  |
| 2 | Organic Italian Parsley Bunch | lift 5.56 |  |
| 3 | Organic Small Bunch Celery | lift 5.50 | ✅ |
| 4 | Clementines | lift 5.40 |  |
| 5 | Organic Bartlett Pear | lift 5.40 |  |
| 6 | Organic Tomato Paste | lift 5.16 |  |
| 7 | Organic Strawberries | lift 5.15 | ✅ |
| 8 | Organic Yellow Peaches | lift 5.15 |  |
| 9 | Organic Ginger Root | lift 5.14 |  |
| 10 | Organic Baby Spinach | lift 5.14 | ✅ |

#### Гибрид FP-Growth + 1R — пользователь #107594

История: 41 товаров; следующий заказ: 37 товаров; попаданий: **4**. Latency: 65.0 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Organic Strawberries | RRF 0.0278 | ✅ |
| 2 | Organic Baby Spinach | RRF 0.0270 | ✅ |
| 3 | Organic Baby Arugula | RRF 0.0261 |  |
| 4 | Organic Small Bunch Celery | RRF 0.0249 | ✅ |
| 5 | Limes | RRF 0.0248 | ✅ |
| 6 | Organic Raspberries | RRF 0.0248 |  |
| 7 | Organic Lemon | RRF 0.0244 |  |
| 8 | Organic Hass Avocado | RRF 0.0241 |  |
| 9 | Organic Garlic | RRF 0.0239 |  |
| 10 | Organic Yellow Onion | RRF 0.0238 |  |

#### A3 — правила + NB-ранжирование — пользователь #107594

История: 41 товаров; следующий заказ: 37 товаров; попаданий: **4**. Latency: 16.6 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Garlic | скор 1.00 | ✅ |
| 2 | Limes | скор 0.99 | ✅ |
| 3 | Banana | скор 0.98 |  |
| 4 | Organic Blueberries | скор 0.98 | ✅ |
| 5 | Organic Avocado | скор 0.98 |  |
| 6 | Cucumber Kirby | скор 0.97 |  |
| 7 | Large Lemon | скор 0.97 | ✅ |
| 8 | Organic Garlic | скор 0.96 |  |
| 9 | Jalapeno Peppers | скор 0.95 |  |
| 10 | Boneless Skinless Chicken Breasts | скор 0.94 |  |

#### Item-based CF — пользователь #107594

История: 41 товаров; следующий заказ: 37 товаров; попаданий: **4**. Latency: 11.1 мс.

| # | Товар | Скор | Попадание |
|---|---|---|---|
| 1 | Organic Strawberries | близость 6.429 | ✅ |
| 2 | Organic Baby Spinach | близость 6.136 | ✅ |
| 3 | Organic Garlic | близость 6.056 |  |
| 4 | Organic Hass Avocado | близость 5.959 |  |
| 5 | Organic Yellow Onion | близость 5.795 |  |
| 6 | Limes | близость 5.519 | ✅ |
| 7 | Organic Small Bunch Celery | близость 5.331 | ✅ |
| 8 | Organic Italian Parsley Bunch | близость 5.283 |  |
| 9 | Organic Red Onion | близость 5.209 |  |
| 10 | Fresh Cauliflower | близость 5.133 |  |

---

## 12. Где лежат артефакты

| Файл | Содержание |
|---|---|
| `docs/RESULTS.md` | этот файл: результаты, примеры и карта данных |
| `reports/report_<tag>.md` | авто-отчёт эксперимента (таблицы) |
| `reports/tables/benchmark_<tag>.csv` | единый бенчмарк всех моделей |
| `reports/tables/{val,test}_metrics_<tag>.csv` | метрики A1/A2/A3 и baseline |
| `reports/tables/explainers_<tag>.csv` | fidelity/глубина/стабильность |
| `reports/tables/cold_start_<tag>.csv` | cold-start |
| `reports/tables/k_selection_<tag>.csv` | подбор k |
| `reports/figures/*.png` | фигуры отчёта и скриншоты UI |
| `artifacts/rules_<tag>.parquet` | правила FP-Growth для A1/A2/A3 |
| `artifacts/kmeans_<tag>.joblib` | K-means |
| `artifacts/topn_<tag>.parquet` | top-N рекомендации всех моделей |
| `artifacts/ui_bundle_<tag>.joblib` | демо-бандл для интерфейса |

## 13. Как воспроизвести

```powershell
.venv\Scripts\python.exe run_experiments.py --smoke
.venv\Scripts\python.exe scripts\benchmark_all.py --tag n20000_s01
.venv\Scripts\python.exe scripts\make_figures.py --tag n20000_s01
.venv\Scripts\python.exe scripts\make_results_doc.py --tag n20000_s01
.venv\Scripts\python.exe ui\server.py --tag n20000_s01 --port 8000 --open
```
