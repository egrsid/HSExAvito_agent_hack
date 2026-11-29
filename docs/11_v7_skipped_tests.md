# Пропущенные тесты v7

На Windows в ветке `feat/v7-participant-a` прошли 108 тестов из 117. Девять тестов были пропущены условиями `unittest`: три требуют Linux, шесть требуют C++-компилятора в `PATH`.

| Задача или компонент | Тест | Требование |
|---|---|---|
| Раннер, лимит CPU и завершение дочерних процессов | `test_input_gate.RunnerGateTests.test_cpu_limit_and_normal_exit_kill_descendants_before_return` | Linux |
| Раннер, лимиты памяти и времени | `test_input_gate.RunnerGateTests.test_linux_limits_distinguish_memory_wall_and_overall_deadline` | Linux |
| Раннер, тайм-аут и завершение дочерних процессов | `test_input_gate.RunnerGateTests.test_wall_kills_descendants` | Linux |
| Задача 8, версия 8-3 | `test_online_cases.SeedIntegrationTests.test_problem8_3_fails_on_parallel_edge_overflow` | C++ |
| Задача 2, компиляция и кеш | `test_runner.TestProblemRunnerControlInputs.test_problem2_cpp_compilation_and_caching` | C++ |
| Задача 3, альтернативный ответ и версия 3-1 | `test_runner.TestProblemRunnerControlInputs.test_problem3_accepts_alternative_and_catches_3_1_bug` | C++ |
| Задача 7, проверка допустимых таблиц | `test_runner.TestProblemRunnerControlInputs.test_problem7_accepts_valid_tables_on_samples` | C++ |
| Задача 10, сохранение ответа при мутациях | `test_strategies.TestStrategy7Mutations.test_problem10_mutations_preserve_reference_answer` | C++ |
| Задача 8, версия 8-1 | `test_strategies.TestStrategy7Mutations.test_problem8_swap_s_t_finds_8_1` | C++ |

## Повторный прогон

Из корня репозитория в Linux или WSL. Нужны Python 3, один из `g++`, `clang++` или `c++` в `PATH` и распакованный исходный набор задач `problems/`. Каталог `problems/` игнорируется Git, поэтому в свежем клоне его нужно добавить отдельно. Ключ Qwen для этих девяти тестов не нужен.

```bash
python3 --version
command -v g++ || command -v clang++ || command -v c++
PYTHONPATH=tests python3 -B -m unittest -v \
  test_input_gate.RunnerGateTests.test_cpu_limit_and_normal_exit_kill_descendants_before_return \
  test_input_gate.RunnerGateTests.test_linux_limits_distinguish_memory_wall_and_overall_deadline \
  test_input_gate.RunnerGateTests.test_wall_kills_descendants \
  test_online_cases.SeedIntegrationTests.test_problem8_3_fails_on_parallel_edge_overflow \
  test_runner.TestProblemRunnerControlInputs.test_problem2_cpp_compilation_and_caching \
  test_runner.TestProblemRunnerControlInputs.test_problem3_accepts_alternative_and_catches_3_1_bug \
  test_runner.TestProblemRunnerControlInputs.test_problem7_accepts_valid_tables_on_samples \
  test_strategies.TestStrategy7Mutations.test_problem10_mutations_preserve_reference_answer \
  test_strategies.TestStrategy7Mutations.test_problem8_swap_s_t_finds_8_1
```

Для проверки полного набора запусти `python3 -B -m unittest discover -s tests -v`. В отчёте повторного прогона укажи версию ОС и компилятора, итог и оставшиеся пропуски, если они есть.
