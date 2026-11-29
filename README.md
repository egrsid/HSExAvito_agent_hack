# HSExAvito_agent_hack
## Запуск для организаторов

Нужен Linux с Python 3.12.3, `g++`, `unzip`, `curl` и GNU `timeout`.
Задайте `TEAM_API_KEY` и `HACK_TOKEN` в окружении.

```bash
# Все пять задач, общий лимит 30 минут
timeout -k 2s 1798s bash scripts/run_closed.sh /path/to/problems.zip work/closed

# Одна задача, общий лимит 6 минут
RUN_SECONDS=320 SUBMIT_TIMEOUT=20s \
  timeout -k 2s 358s bash scripts/run_closed.sh /path/to/task work/closed-one
```

Скрипт принимает одну задачу, каталог задач или ZIP. Он обновляет
`submission_latest.zip` по мере подтверждения кандидатов и в конце
отправляет непустой архив официальным `client.py`. Отчёт `report.json`,
архив и ответ судьи `submission_response.json` сохраняются в рабочем каталоге.

Команда проверяет входы локально, сохраняет подтверждённые случаи и передаёт их конкурсному клиенту. Скрипты работают на Python 3.11+ без дополнительных пакетов.

Распакуйте `problems.zip` в корень репозитория. Для задач на C++ нужен `g++`, `clang++` или Visual Studio с инструментами C++. Если компилятор не определяется, укажите `--cxx`. По возможности используйте GCC для исходников с заголовками GNU.

## Локальная проверка в PowerShell

```powershell
$env:PYTHONIOENCODING = 'utf-8'
$first = (python -B submit_tests.py first | ConvertFrom-Json).file
python -B submit_tests.py submit $first --fixture fixtures/judge_first.json --interval 0
python -B search_wa.py problems/8 8-2 --response fixtures/qwen_8.json
python -B bench_time.py
python -B submit_tests.py seed
python -B submit_tests.py pack work/batch.zip --limit 10
python -B submit_tests.py progress
```

`seed` повторяет конкретные входы и небольшие серии из брифа. Он записывает только заново подтверждённые случаи. Общий журнал, входы и замеры лежат в `work/`. Скрипт сравнивает числовой вывод задачи 8 и проверяет смысл маршрутов и таблиц для задач 3 и 7. `bench_time.py --version 2-5` повторяет замер для второй задачи.

Чтобы проверить на фикстуре разные вердикты внутри ZIP, соберите пачку из `8-2.in` после поиска и `9-5.in` после подтверждённого замера в Linux.

```powershell
$journal = python -B submit_tests.py progress | ConvertFrom-Json
$wa = ($journal.candidates | Where-Object version -eq '8-2' | Select-Object -First 1).path
$tle = ($journal.candidates | Where-Object version -eq '9-5' | Select-Object -First 1).path
python -B submit_tests.py pack work/demo-batch.zip "work/$wa" "work/$tle"
python -B submit_tests.py submit work/demo-batch.zip --fixture fixtures/judge_batch.json
```

Фикстуры показывают ожидаемый маршрут проверки. Их результаты видны в журнале попыток и не прибавляют конкурсных баллов в локальной сводке.

## Форматы ввода и запуск в Linux

`python3 -m harness run` проверяет входы для задач 1–10 из каталога репозитория `problems/` перед запуском эталона. То же правило работает в `ProblemRunner.evaluate_input` и `evaluate_file`. Для другого набора задач можно передать `validate=...`, функцию от байтов входа. Результат проверки находится в `reference.verdict`. `INVALID_INPUT` означает отклонение формата, `SKIPPED_BUDGET` — исчерпание локального бюджета, `VALIDATOR_ERROR` — сбой валидатора. В этих случаях список результатов версий пуст.

Обычный локальный запуск подходит для доверенных конкурсных материалов. Для недоверенного кода используйте Linux-контейнер с `--network none`. Команда ниже запускает тесты из архива коммита. Контейнер получает условия, исходники решений и контрольные материалы в режиме чтения. Запустите команду из корня репозитория с заранее установленным образом.

```sh
contest_fixtures="$(pwd)"
git archive HEAD | docker run --rm --init -i --pull=never --network none \
    --read-only --tmpfs /repo:exec --tmpfs /tmp:exec \
    --mount "type=bind,src=$contest_fixtures/problems,dst=/fixtures/problems,readonly" \
    --workdir /repo python:3.12-bookworm sh -ec '
      tar -xf -
      ln -s /fixtures/problems problems
      python3 -B -m unittest discover -s tests -v
    '
```

Для запуска на контрольном входе вместо тестов укажите `printf "2 1\n1 1\n1 2\n" | python3 -B -m harness run 4 -`.

## Локальная репетиция финала

```powershell
python -B -m harness --problems-dir problems --cache-dir work/rehearsal-cache rehearse --output work/rehearsal-1 --cases 32 --seconds 60
```

Команда находит папки задач и решения вида `<ID>-correct.py` и `<ID>-<номер>.py`. Также поддерживается расширение `.cpp` при наличии GCC или Clang. На выходе создаётся `report.json` со статусом каждой задачи и версии, а для подтверждённых локальных расхождений по ответу сохраняется вход. Выходной каталог должен быть новым или пустым.

Для знакомых задач из корневого `problems/` используются встроенные проверки. Для незнакомой задачи с фиксированным числом целочисленных полей и единственным ответом можно заранее положить рядом с условием файл `rehearsal.json` с доверенным описанием формата. Например, для двух независимых целых полей в диапазонах 1–100 и 0–10:

```json
{"output": "tokens", "integer_ranges": [[1, 100], [0, 10]]}
```

Для неизвестного формата без такого описания команда пробует примеры из блоков кода «Ввод» и «Вывод» в `statement.md` и помечает расхождения как требующие независимого чекера. Код возврата 1 означает, что отчёт содержит неполные результаты или подходящих задач не нашлось. Действия команды локальны. На Windows раннер использует таймаут по реальному времени, а измерения CPU, лимиты памяти и калибровка TLE доступны в Linux.

## Конкурсный запуск

После установки `TEAM_API_KEY` и `HACK_TOKEN` в окружении участник команды может отдельно запустить запрос к модели и отправку. Поиск поддерживает задачи 2, 3, 6, 7, 8 и 10. Проверка задачи 8 допускает графы в полном диапазоне условия. Для остальных задач есть локальные серии из брифа.

```powershell
python -B search_wa.py problems/8 8-2 --live
python -B submit_tests.py submit $first
python -B submit_tests.py status ID_ПОСЫЛКИ
python -B submit_tests.py progress --live
python -B submit_tests.py submit work/batch.zip
```

Если сеть прервалась, повторите ту же команду с тем же файлом. Журнал сохранит ключ для повтора загрузки тех же байтов.

Проверки кода запускаются командой `python -B -m unittest discover -s tests`.

## Автономный запуск v3 для новых и закрытых задач финала

Единый шорткат `run_agent.py` принимает любую папку задачи или корень с произвольными подпапками задач (`11..15`, `A..E` и т.д.) и прогоняет конвейер из 5 фаз:

1. **Фаза 0 (`Auto-Bootstrapper` + `self_check`)**: использует доверенный профиль, `profile.json`/`rehearsal.json` или синтезирует `validate_input` / `check_output` через Qwen в изолированном воркере (`harness/strategies/isolated_worker.py`) с обязательной самопроверкой на примерах условия и 1 попыткой исправления. Поддерживает `exact`, `float` (`eps`) и `multiple` ответы.
2. **Фаза 1 (`Static Suspect Card`, 0 токенов)**: сравнивает каждую версию с эталоном (`harness/strategies/signals.py`) — размеры статических буферов, `int32` переполнения, `float` в целых задачах, глубина циклов, `O(N^2)` аллокации, BFS без `visited`, малые модули хэшей, `set_int_max_str_digits`.
3. **Фаза 2 (`Universal Micro-Fuzzer`, 0 токенов)**: подставляет подозрительные константы `C-1, C, C+1` в примеры и генерирует стресс/граничные тесты по форме входа (графы + цепочки ромбов + `M=10^5`, строки + коллизии, полигоны, турниры, пары чисел, большие числа).
4. **Фаза 3 (`Generator Synthesis + CPU Slope Loop`)**: синтезирует Python-генераторы `generate(rng)` через Qwen в рамках `TokenBudget` (`100k` вх. / `500k` вых. в час) с обратной связью по росту времени CPU (`cpu_growth`) для дожима `TLE`.
5. **Фаза 4 (`Отчёт и минимизация`)**: сохраняет минимальный по байтам контртест в `candidates/` и формирует `report.json` с разбивкой по фазам, вердиктам, расходу токенов и командами воспроизведения.

```sh
# Локальный прогон без запросов к LLM (0 токенов)
python3 -B run_agent.py problems --work work/v3-zero-llm --mode zero-llm --token-budget 0 --seconds 120

# Полный автономный режим для незнакомой папки задач финала (с Qwen)
python3 -B run_agent.py path/to/final_problems --work work/v3-final --seconds 300 --token-budget 100000
```

## Локальный запуск финала v5 и воспроизведение

Для профилей открытого финала распакуйте набор в `problems_final`. Для замеров CPU используйте Linux и компилятор, соответствующий конкурсной среде по доступной информации.

```sh
python3 -B run_agent.py problems_final --work work/v5-final --mode zero-llm --seconds 300 --seed 27
```

Сначала каждая задача получает короткий локальный раунд. Отдельная фаза проверяет растущие нагрузки на Linux. `report.json` показывает версию Python и компилятора, лимиты, причины завершения и число подтверждённых локально версий. Перезапуск с тем же `--work` восстанавливает подтверждённые входы при совпадении набора, среды и хэша. Для другого набора или изменения исходников используйте другой рабочий каталог.

В поле `repro_command` рядом с результатом версии сохранена команда с `--replay`. Она повторяет эталон и конкретную версию с тем же профилем и проверяет отпечатки файлов. Для профиля, созданного через Qwen, воспроизведение читает сохранённый ответ модели локально. Для длительных измерений укажите больший `--seconds` при воспроизведении.

В v6 повторяйте `--version`, чтобы ограничить поиск списком незачтённых ID. Чтобы независимо подтвердить один вход, укажите его через `--confirm` и задайте ожидаемый вердикт.

```sh
python3 -B run_agent.py problems_final --version 2-5 --version 4-5 --mode zero-llm --work work/v6-open
python3 -B run_agent.py problems_final --version 4-5 --confirm work/incoming/4-5.in --expect TLE --work work/v6-confirm-4-5
```

Для локального повторного подтверждения MLE нужен явный `--allow-mle`. Используйте его для очереди отправки после сверки правил платформы. Отчёт сохраняет локальные замеры CPU, RSS и объём памяти по лимиту задачи.

В v7 у найденной версии поле `search_candidate` содержит отпечаток задачи, ID версии, путь и SHA‑256 входа, семейство, seed, гипотезу и наблюдаемый вердикт. Запись со статусом `needs_confirmation` передаётся на независимый повтор. В `synthesis_rounds` видны параметры, причины отклонения и число повторных входов, которые поиск пропустил.

Рецепты для шести открытых ресурсных версий запускаются отдельно от общего поиска. [Передача ресурсных тестов](docs/09_v6_participant_b_handoff.md)

## Запуск автономного агента на скрытых задачах (v8, 30 минут)

```sh
python3 -B run_agent.py /path/to/hidden_problems \
  --work work/hidden-final \
  --export-zip work/hidden-final/submission_latest.zip \
  --mode full \
  --seconds 1740 \
  --token-budget 250000 \
  --seed 27
```

После каждой локально подтверждённой находки архив `--export-zip` (по умолчанию `<work>/submission_latest.zip`) обновляется атомарно. При положительном A/B-замере RAG дополнительно передаётся `--rag-index fixtures/rag_bank_v8.json`.
