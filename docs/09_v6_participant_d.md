# Финальный журнал v6 для участника D

Команды принимают доверенный архив открытого финала. Журнал хранится в
`<work>/open-final/<префикс SHA-256>/`. Полный отпечаток условий и исходников
хранится в SQLite, вместе с подтверждениями, попытками и последним снимком
платформы. `--manifest` сверяет архив с секцией `open_final` манифеста v5.

Пример запуска из корня отдельной ветки в PowerShell

```powershell
$final = "$env:USERPROFILE\Downloads\Telegram Desktop\problems_final.zip"
$manifest = '..\evaluation-manifest-v5.json'
$common = @('--archive', $final, '--manifest', $manifest)

python -m harness.final_submissions @common progress --live
python -m harness.final_submissions @common register path/to/5-5.in WA --cxx g++
python -m harness.final_submissions @common pack work/final-batch.zip
python -m harness.final_submissions @common submit work/final-batch.zip
python -m harness.final_submissions @common status ID_ИЗ_ОТВЕТА
python -m harness.final_submissions @common regression --cxx g++
```

Обновите путь к манифесту под свой checkout. Если манифест ещё не создан,
его генерирует `python -m harness.evaluation_manifest`. Для работы с платформой
нужен `HACK_TOKEN` финального тура в окружении. Для `submit`, `status` и
`progress` доступен `--fixture путь.json`. В фикстуре `progress.results`
должен содержать все 25 ID. Ответы фикстур хранятся в режиме `fixture`.

`register` заново прогоняет исходники из архива с профилем задачи. В журнал
попадают ровно те байты, которые прошли повтор. Поддерживаются WA, RE и TLE.
Для TLE нужен калиброванный повтор на Linux. Подтверждение MLE зависит от
поддержки раннера и правил платформы.

`pack` без явного списка выбирает одну открытую подтверждённую версию.
Для WA-пакета из нескольких версий можно указать `--limit`.
Чтобы отправить отдельный вход новой категории, передайте `X-Y.in` напрямую
в `submit`. После обрыва повторите команду с тем же именем и байтами.
Журнал переиспользует ключ повтора. После выдачи ID можно проверять
посылку командой `status`. Причины отклонения видны в результате проверки
статуса и в журнале попыток.

Локальные повторы показаны в `locally_confirmed_versions`. Актуальные зачёты
и время проверки показаны в `platform`. Поле `complete` становится истинным
после получения `HACKED` для всех 25 версий. `regression` повторяет каждый
зарегистрированный вход и возвращает ненулевой код, если зарегистрированных
входов нет или какой-либо из них перестал воспроизводиться.
