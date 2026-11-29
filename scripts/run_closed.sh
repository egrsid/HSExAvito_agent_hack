#!/usr/bin/env bash
set -euo pipefail

input=${1:?Укажи путь к задаче, каталогу задач или ZIP}
work=${2:?Укажи рабочий каталог}
: "${TEAM_API_KEY:?Задай TEAM_API_KEY в окружении}"
: "${HACK_TOKEN:?Задай HACK_TOKEN в окружении}"

mkdir -p "$work"
archive="$work/submission_latest.zip"

if [[ "$input" == *.zip ]]; then
  mkdir -p "$work/input"
  unzip -oq "$input" -d "$work/input"
  input="$work/input"
  if [[ ! -f "$input/statement.md" && ! -f "$input/profile.json" ]]; then
    mapfile -t dirs < <(find "$input" -mindepth 1 -maxdepth 1 -type d ! -name '__MACOSX')
    if [[ ${#dirs[@]} -eq 1 ]]; then
      input=${dirs[0]}
    fi
  fi
fi

rc=0
/usr/bin/python3 -B run_agent.py "$input" \
  --mode full --compiler g++ --seconds "${RUN_SECONDS:-1740}" \
  --token-budget 250000 --seed 27 --work "$work" --export-zip "$archive" || rc=$?
case "$rc" in
  0|1) ;;
  *) exit "$rc" ;;
esac

[[ -f "$archive" ]] || { echo "Агент не создал ZIP" >&2; exit 1; }
/usr/bin/python3 -B -c \
  'import sys, zipfile; z = zipfile.ZipFile(sys.argv[1]); sys.exit(0 if z.namelist() and z.testzip() is None else "Нет проверенных файлов для отправки")' \
  "$archive"

curl -fsS --max-time 8 \
  https://hack-contest.hse-hack-club.ru/client.py -o "$work/client.py"
timeout "${SUBMIT_TIMEOUT:-25s}" /usr/bin/python3 -B "$work/client.py" submit "$archive" \
  | tee "$work/submission_response.json"
