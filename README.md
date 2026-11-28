# HSExAvito_agent_hack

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
    --read-only --tmpfs /repo:exec --tmpfs /tmp \
    --mount "type=bind,src=$contest_fixtures/problems,dst=/fixtures/problems,readonly" \
    --mount "type=bind,src=$contest_fixtures/hackaton_info,dst=/fixtures/hackaton_info,readonly" \
    --workdir /repo python:3.12-bookworm sh -ec '
      tar -xf -
      ln -s /fixtures/problems problems
      ln -s /fixtures/hackaton_info hackaton_info
      python3 -B -m unittest discover -s tests -v
    '
```

Для запуска конкретного доверенного входа в контейнере замените последнюю команду на `python3 -B -m harness run 3 /fixtures/hackaton_info/solution_examples/3-3.in`.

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
