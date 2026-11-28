"""Проверяет входы из ответа Qwen или сохранённого JSON."""

import argparse
from itertools import repeat
import json
import os
from pathlib import Path
from time import monotonic
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import uuid4

from check_answers import answer
from countertests import ROOT, WORK, Runner, VERSIONS, database, save_candidate, solution
from harness.checkers import CUSTOM_CHECKERS
from harness.input_gate import InputBudgetExceeded, validate_contest_candidate


def parsed_reply(reply):
    usage = reply.get("usage") if isinstance(reply, dict) else None
    if isinstance(reply, dict) and "choices" in reply:
        message = reply["choices"][0]["message"]["content"]
        if not isinstance(message, str):
            raise ValueError("Ожидается текстовый ответ Qwen")
        message = message.strip()
        if message.startswith("```") and message.endswith("```"):
            message = message.split("\n", 1)[1][:-3]
        reply = json.loads(message)
    if not isinstance(reply, dict) or not isinstance(reply.get("assumption"), str):
        raise ValueError("В ответе нужно поле assumption")
    cases = reply.get("cases")
    if not isinstance(cases, list) or not 1 <= len(cases) <= 3:
        raise ValueError("В ответе нужен список из 1–3 входов")
    for case in cases:
        if not isinstance(case, dict) or not all(
            isinstance(case.get(key), str) for key in ("input", "explanation")
        ):
            raise ValueError("Для каждого входа нужны input и explanation")
    return reply["assumption"], cases, usage


def ask_qwen(directory, target, previous):
    task = directory.name
    key = os.environ.get("TEAM_API_KEY")
    if not key:
        raise ValueError("Для --live укажите TEAM_API_KEY в окружении")
    context = {
        "statement": (directory / "statement.md").read_text(encoding="utf-8-sig"),
        "reference": solution(directory, f"{task}-correct").read_text(encoding="utf-8-sig"),
        "variant": solution(directory, target).read_text(encoding="utf-8-sig"),
        "previous": previous[-10:],
    }
    payload = {
        "model": "Qwen/Qwen3-Coder-Next",
        "max_tokens": 2048,
        "messages": [
            {"role": "system", "content": (
                'Подбери допустимые входы для поиска неверного ответа '
                'в олимпиадной задаче. Верни только JSON вида '
                '{"assumption":"конкретное допущение в коде",'
                '"cases":[{"input":"полный текст входа","explanation":"почему"}]}. '
                'Дай от одного до трёх разных входов. Учитывай условие и предыдущие попытки.'
            )},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
    }
    request = Request(
        "https://hack-contest.hse-hack-club.ru/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as error:
        raise ValueError(f"Qwen вернул HTTP {error.code}") from error
    except URLError as error:
        raise ValueError("Не удалось подключиться к Qwen") from error


def review_case(directory, data, runner, work, *, versions=None):
    task = int(directory.name)
    validate_contest_candidate(task, data)
    reference = runner.run(solution(directory, f"{task}-correct"), data)
    if reference.issue or reference.code != 0:
        raise ValueError(reference.issue or f"Эталон завершился с кодом {reference.code}")
    checker = CUSTOM_CHECKERS.get(str(task))
    if checker is not None:
        input_text = data.decode("ascii")
        reference_output = reference.stdout.decode("utf-8", errors="replace")
        control = checker(input_text, reference_output, reference_output)
        if not control.ok:
            raise ValueError(f"Некорректный ответ эталона: {control.reason}")
    else:
        expected = answer(task, None, reference.stdout)
    observations = {}
    for number in versions if versions is not None else range(1, 6):
        version = f"{task}-{number}"
        try:
            result = runner.run(solution(directory, version), data)
        except (ValueError, OSError) as error:
            observations[version] = f"Ошибка запуска: {error}"
            continue
        if result.issue:
            observations[version] = result.issue
            continue
        if result.code != 0:
            evidence = f"RE, код выхода {result.code}"
            path = save_candidate(work, version, data, "RE", evidence)
            observations[version] = f"RE, {path}"
            continue
        if checker is not None:
            checked = checker(input_text, reference_output, result.stdout.decode("utf-8", errors="replace"))
            if checked.verdict != "WA":
                observations[version] = "Допустимый ответ" if checked.ok else f"Ошибка чекера: {checked.reason}"
                continue
            evidence = checked.reason
        else:
            try:
                actual = answer(task, None, result.stdout)
                if actual == expected:
                    observations[version] = "Совпало с эталоном"
                    continue
                evidence = f"Эталон: {str(expected)[:160]}. Версия: {str(actual)[:160]}"
            except ValueError as error:
                evidence = f"Неверный формат или смысл ответа: {error}"
        path = save_candidate(work, version, data, "WA", evidence)
        observations[version] = f"WA, {path}"
    return observations


def attempt_summary(report):
    return {
        "assumption": report["assumption"],
        "cases": [
            {"explanation": case["explanation"], "issue": case.get("issue"),
             "wa": [version for version, note in case.get("versions", {}).items()
                    if note.startswith(("WA, ", "RE, "))]}
            for case in report["cases"]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", type=Path)
    parser.add_argument("version")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--response", type=Path, action="append")
    source.add_argument("--live", action="store_true")
    parser.add_argument("--attempts", type=int, default=1, help="Число запросов в режиме --live")
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--cxx")
    args = parser.parse_args()
    directory = args.task
    if args.version not in VERSIONS or args.version.rsplit("-", 1)[0] != directory.name:
        parser.error("Версия должна относиться к указанной папке задачи")
    if directory.name not in ("2", "3", "6", "7", "8", "10"):
        parser.error("Поддерживаются задачи 2, 3, 6, 7, 8 и 10")
    if args.attempts < 1:
        parser.error("--attempts должен быть положительным")
    expected_dir = ROOT / "problems" / directory.name
    if not directory.is_dir() and expected_dir.is_dir():
        directory = expected_dir
    logs = args.work / "search"
    logs.mkdir(parents=True, exist_ok=True)
    previous = []
    for path in sorted(logs.glob(f"{args.version}-*.json"), key=lambda item: item.stat().st_mtime):
        old = json.loads(path.read_text(encoding="utf-8"))
        if "assumption" in old:
            previous.append(attempt_summary(old))
    runner = Runner(args.work, compiler=args.cxx)
    with database(args.work) as db:
        known = {row[0] for row in db.execute("SELECT DISTINCT version FROM candidates")}
    found = set()
    started = monotonic()
    first_wa = None
    checked = 0
    for response in args.response or repeat(None, args.attempts):
        report = {"source": str(response) if response else "qwen", "cases": []}
        received = False
        try:
            raw = json.loads(response.read_text(encoding="utf-8-sig")) if response else (
                ask_qwen(directory, args.version, previous)
            )
            received = True
            if isinstance(raw, dict):
                report["usage"] = raw.get("usage")
            assumption, cases, _ = parsed_reply(raw)
            report["assumption"] = assumption
            for case in cases:
                entry = {"explanation": case["explanation"]}
                try:
                    data = (case["input"].strip() + "\n").encode("ascii")
                    entry["versions"] = review_case(directory, data, runner, args.work)
                    checked += 1
                    for version, observation in entry["versions"].items():
                        if observation.startswith(("WA, ", "RE, ")) and version not in known:
                            found.add(version)
                            if first_wa is None:
                                first_wa = round(monotonic() - started, 3)
                except InputBudgetExceeded as error:
                    entry["skipped"] = "skipped_budget"
                    entry["issue"] = str(error)
                except (ValueError, OSError) as error:
                    entry["issue"] = str(error)
                report["cases"].append(entry)
        except (ValueError, OSError, KeyError, IndexError, TypeError) as error:
            report["issue"] = str(error)
        report["new_versions"] = sorted(found)
        report["first_new_wa_seconds"] = first_wa
        path = logs / f"{args.version}-{uuid4().hex}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if "assumption" in report:
            previous.append(attempt_summary(report))
        if args.live and (found or not received):
            break
    return 0 if checked else 1


if __name__ == "__main__":
    raise SystemExit(main())
