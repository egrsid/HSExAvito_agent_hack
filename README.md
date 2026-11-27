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

Чтобы проверить на фикстуре разные вердикты внутри ZIP, соберите пачку из `8-2.in` и `9-5.in` после поиска и замера.

```powershell
$journal = python -B submit_tests.py progress | ConvertFrom-Json
$wa = ($journal.candidates | Where-Object version -eq '8-2' | Select-Object -First 1).path
$tle = ($journal.candidates | Where-Object version -eq '9-5' | Select-Object -First 1).path
python -B submit_tests.py pack work/demo-batch.zip "work/$wa" "work/$tle"
python -B submit_tests.py submit work/demo-batch.zip --fixture fixtures/judge_batch.json
```

Фикстуры показывают ожидаемый маршрут проверки. Их результаты видны в журнале попыток и не прибавляют конкурсных баллов в локальной сводке.

## Конкурсный запуск

После установки `TEAM_API_KEY` и `HACK_TOKEN` в окружении участник команды может отдельно запустить запрос к модели и отправку. Поиск поддерживает задачи 2, 3, 7 и 8. Для задачи 8 локальный прогон WA ограничен 2000 вершинами и 10 000 рёбрами, поскольку некоторые версии выделяют память пропорционально квадрату числа вершин. Для остальных задач есть локальные серии из брифа.

```powershell
python -B search_wa.py problems/8 8-2 --live
python -B submit_tests.py submit $first
python -B submit_tests.py status ID_ПОСЫЛКИ
python -B submit_tests.py progress --live
python -B submit_tests.py submit work/batch.zip
```

Если сеть прервалась, повторите ту же команду с тем же файлом. Журнал сохранит ключ для повтора загрузки тех же байтов.

Проверки кода запускаются командой `python -B -m unittest discover -s tests`.
