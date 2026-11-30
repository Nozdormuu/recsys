# Изменения: кэш правил FP-Growth в parquet

Дата: 2026-11-30
Задача: перестать пересчитывать правила FP-Growth на каждый запуск
(«часы» на дефолтном `min_support=0.002`), кэшировать `RuleSet` в parquet
с проверкой актуальности.

## Обновлённые файлы

### 1. `src/models/rules.py`
- `RuleSet.save(path)` — теперь рядом с `<name>.parquet` пишет `<name>.universe.json`
  (универсум раньше терялся при загрузке).
- `RuleSet.load(path)` — читает `<name>.universe.json`, если он есть.
- Новое: `_transactions_fingerprint(transactions)` — sha256 по всем транзакциям.
- Новое: `rules_signature(cfg, transactions, ...)` — отпечаток параметров майнинга
  (support/confidence/lift, длины наборов/антецедентов, max_items) + sha256 транзакций.
- Новое: `load_or_mine_rules(cfg, transactions, path, force=False, ...)`:
  - если есть `<name>.parquet` и `<name>.meta.json` с совпавшей сигнатурой —
    читает кэш (секунды вместо майнинга);
  - иначе майнит заново и сохраняет parquet + meta + universe.
- Добавлены импорты `hashlib`, `json`, `pathlib.Path`.

### 2. `run_experiments.py`
- `mine_rules(...)` заменён на `load_or_mine_rules(..., force=args.rerun_rules)`
  (строка ~174).
- Новый флаг `--rerun-rules` — принудительно перемайнить, игнорируя кэш.
- Убран дублирующий вызов `global_rules.save()` в конце прогона (теперь
  сохранение делает `load_or_mine_rules`).
- В импорте `src.models.rules` `mine_rules` заменён на `load_or_mine_rules`.

## Что появляется в `artifacts/`

```
artifacts/rules_<tag>.parquet          правила (как раньше)
artifacts/rules_<tag>.universe.json    универсум товаров
artifacts/rules_<tag>.meta.json        сигнатура для проверки кэша
```

Если данные или пороги меняются, сигнатура не совпадёт — правила
пересчитаются автоматически (в логе: `cached rules ... are stale — re-mining`).

## Скорость (замер на order_products__prior, 32.4 млн строк)

| формат  | чтение | размер |
|---------|--------|--------|
| parquet | 0.88 с | 117 MB |
| CSV     | 1.46 с | 610 MB |

Parquet ~1.7x быстрее по чтению и ~5x компактнее. Главный выигрыш — не формат,
а кэш **правил**: повторный прогон с тем же `--tag` пропускает FP-Growth.

## Как пользоваться

```powershell
# первый прогон — майнит и кэширует правила
.venv\Scripts\python.exe run_experiments.py --smoke

# повторный прогон с тем же тегом — берёт правила из parquet (быстро)
.venv\Scripts\python.exe run_experiments.py --smoke

# принудительно перемайнить (например, после правок в данных)
.venv\Scripts\python.exe run_experiments.py --smoke --rerun-rules
```
