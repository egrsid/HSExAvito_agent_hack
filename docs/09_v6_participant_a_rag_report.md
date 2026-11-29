# Harness v6 — Отчёт участника A (RAG)

## Что реализовано

1. **Воспроизводимый банк подтверждённых карточек** ([rag_bank.py](file:///Users/holdhype/HSExAVITO/HSExAvito_agent_hack/harness/strategies/rag_bank.py)):
   - Схема `RagCard` (`schema_version=1`): `card_id`, `input_shape`, `structure_tags`, `signal_codes`, `diff_signal`, `diff_keywords`, `hypothesis`, `family`, `construction`, `verdict`, `language`, `parameters`, `verification` (`source_dataset`, `problem_id`, `version_id`, `statement_sha256`, `input_sha256`, `confirmed_verdict`, `confirm_reason`, `confirm_attempts`, `reverified`).
   - Жёсткий фильтр при сборке `build_rag_bank`:
     - пропускаются **только повторно подтверждённые** находки (`confirm_with_runner`, `reverified=True`);
     - жёстко исключаются `dev20_holdout`, `open_final` (через манифест D и `--exclude-dir`) и любые близкие дубликаты (Jaccard ≥ 0.80 или совпадение `(input_shape, verdict, family, parameters)`);
     - фиксируется воспроизводимая версия банка (`bank_version = v6-rag-<sha256[:12]>`).
   - Собран воспроизводимый банк [fixtures/rag_bank_v6.json](file:///Users/holdhype/HSExAVITO/HSExAvito_agent_hack/fixtures/rag_bank_v6.json):
     - Версия: `v6-rag-ad069fd63518`
     - Источник: `problems` (`work/journal.sqlite3`), повторно подтверждено 33 кандидата → **18 уникальных карточек** (15 близких дубликатов схлопнуто), **15 SHA-256 хэшей** (`problems_dev/11..20` + `problems_final/1..5`) жёстко исключены.

2. **Локальный ранжировщик и подключение к `generator_synthesis.py`** ([rag_retriever.py](file:///Users/holdhype/HSExAVITO/HSExAvito_agent_hack/harness/strategies/rag_retriever.py), [generator_synthesis.py](file:///Users/holdhype/HSExAVITO/HSExAvito_agent_hack/harness/strategies/generator_synthesis.py)):
   - Скоринг по 4 осям: форма входа и структурные теги (`0.30`), сигналы `SuspectCard` + рост глубины циклов + язык (`0.35`), токены диффа (`0.20`), ожидаемый вердикт (`0.15`).
   - Жёсткие ограничения:
     - не более **2 карточек** (`max_cards=2`) и не более **300 токенов** (`max_tokens=300`, проверяется через `estimate_tokens`);
     - исключение текущей задачи по `problem_id` и `statement_sha256`;
     - исключение уже проверенных семейств (`tried_families`), либо явная аннотация `new_param`, если карточка добавляет непроверенный параметр;
     - порог отсечения `min_score=0.50`: слабое совпадение возвращает `[]` и оставляет запрос Qwen без карточек;
     - подключение в `run_generator_synthesis` **до** `estimate_tokens(user_payload)` и `budget.reserve(...)`;
     - при `rag_index_path=None` запрос байт-в-байт совпадает с v5; ID подставленных карточек логируются в `SynthesisIteration.rag_card_ids`.

3. **Оценка пользы и решение о включении** ([rag_eval.py](file:///Users/holdhype/HSExAVITO/HSExAvito_agent_hack/harness/strategies/rag_eval.py)):
   - Аудит локального подбора на 50 версиях отложенного набора `problems_dev/11..20` с банком `v6-rag-ad069fd63518`:
     - Утечки (совпадения `statement_sha256` с holdout/final): **0**
     - Максимум токенов на карточках: **300 / 300**
     - Охват при `min_score=0.50`: **36 / 50 (72%)** (слабые 28% корректно пропускаются без шума)
     - Top-1 score: `min=0.396`, `avg=0.613`, `max=0.856`
   - **Решение по включению (пункт A.3 плана v6)**:
     - Оставить RAG **опциональным (`rag_index_path=None` по умолчанию)** до завершения живого A/B-прогона с Qwen на зафиксированном holdout из манифеста D (`python3 -B -m harness.strategies.rag_eval --problems problems_dev --problem-id ... --rag-index fixtures/rag_bank_v6.json`).
     - По результатам аудита (72% релевантных попаданий по тегам/сигналам) **векторный поиск не требуется**.

## Команды воспроизведения

```bash
# Пересобрать банк (только повторно подтверждённые из training, с исключением holdout и final)
python3 -B -m harness.strategies.rag_bank \
  --problems problems --journal work/journal.sqlite3 \
  --work work/rag-build --output fixtures/rag_bank_v6.json \
  --dataset-name problems_dev --exclude-dir problems_final --exclude-dir problems_dev

# A/B сравнение RAG vs no-RAG на отложенных задачах (при доступном Qwen API)
python3 -B -m harness.strategies.rag_eval \
  --problems problems_dev --problem-id 11 --problem-id 12 --problem-id 15 \
  --rag-index fixtures/rag_bank_v6.json --work work/rag-ab-eval

# Тесты
python3 -m unittest discover -s tests -q
```
