"""Проверка конкурсных форматов для локального поиска."""

import re

from harness.input_gate import InputBudgetExceeded


def integer(word):
    if re.fullmatch(rb"[+-]?[0-9]{1,12}", word) is None:
        raise ValueError("Ожидается целое число")
    return int(word)


def numbers(line, count):
    words = line.split()
    if len(words) != count:
        raise ValueError("Неверное число значений в строке")
    return [integer(word) for word in words]


def check_range(value, low, high):
    if not low <= value <= high:
        raise ValueError(f"{value} вне диапазона {low}..{high}")


MAX_POLYGON_CHECK_VERTICES = 256


def cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(a, b, p):
    return (
        min(a[0], b[0]) <= p[0] <= max(a[0], b[0])
        and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])
    )


def segments_intersect(a, b, c, d):
    abc, abd = cross(a, b, c), cross(a, b, d)
    cda, cdb = cross(c, d, a), cross(c, d, b)
    return (
        (abc * abd < 0 and cda * cdb < 0)
        or (abc == 0 and on_segment(a, b, c))
        or (abd == 0 and on_segment(a, b, d))
        or (cda == 0 and on_segment(c, d, a))
        or (cdb == 0 and on_segment(c, d, b))
    )


def validate_simple_polygon(vertices):
    count = len(vertices)
    if len(set(vertices)) != count:
        raise ValueError("Вершины многоугольника должны различаться")
    if count > MAX_POLYGON_CHECK_VERTICES:
        raise InputBudgetExceeded("проверка простоты большого многоугольника")
    if count < 3:
        # The statement explicitly includes one and two vertices.
        return
    edges = list(zip(vertices, vertices[1:] + vertices[:1]))
    if sum(a[0] * b[1] - a[1] * b[0] for a, b in edges) == 0:
        raise ValueError("Нулевая площадь многоугольника")
    for i, (a, b) in enumerate(edges):
        c = vertices[(i + 2) % count]
        if cross(a, b, c) == 0 and (on_segment(a, b, c) or on_segment(b, c, a)):
            raise ValueError("Смежные рёбра многоугольника перекрываются")
        for j in range(i + 2, count - (i == 0)):
            c, d = edges[j]
            if segments_intersect(a, b, c, d):
                raise ValueError("Рёбра многоугольника пересекаются")


def validate_input(task, data):
    lines = data.strip().splitlines()
    if not lines:
        raise ValueError("Пустой вход")
    if task == 1:
        if len(lines) != 1:
            raise ValueError("Нужна одна строка")
        for value in numbers(lines[0], 5):
            check_range(value, 1, 10**6)
    elif task == 2:
        if len(lines) != 2:
            raise ValueError("Нужно две строки")
        for line in lines:
            check_range(numbers(line, 1)[0], 1, 10**9)
    elif task == 3:
        count = numbers(lines[0], 1)[0]
        check_range(count, 1, 1000)
        if len(lines) != count + 3:
            raise ValueError("Неверное число строк для файлового менеджера")
        names = lines[1:count + 1]
        if len(set(names)) != count or any(not re.fullmatch(rb"[a-z]{1,2000}", n) for n in names):
            raise ValueError("Имена файлов должны быть допустимыми и уникальными")
        queries = numbers(lines[-2], 1)[0]
        check_range(queries, 1, 10)
        targets = numbers(lines[-1], queries)
        for target in targets:
            check_range(target, 1, count)
        return names, targets
    elif task == 4:
        if len(lines) != 3:
            raise ValueError("Нужны три строки")
        count, capacity = numbers(lines[0], 2)
        check_range(count, 1, 100)
        check_range(capacity, 1, 10000)
        for line in lines[1:]:
            for value in numbers(line, count):
                check_range(value, 1, 100)
    elif task == 5:
        count = numbers(lines[0], 1)[0]
        check_range(count, 1, 1000)
        if len(lines) != count + 1:
            raise ValueError("Неверное число строк с расписанием касс")
        for line in lines[1:]:
            for value, limit in zip(numbers(line, 4), (23, 59, 23, 59)):
                check_range(value, 0, limit)
    elif task == 6:
        if len(lines) != 2:
            raise ValueError("Нужно две строки")
        check_range(numbers(lines[0], 1)[0], 1, 10**9)
        for rate in numbers(lines[1], 31):
            check_range(rate, 1, 10**9)
    elif task == 7:
        count = numbers(lines[0], 1)[0]
        check_range(count, 1, 100)
        if len(lines) != 2:
            raise ValueError("Нужно две строки")
        scores = numbers(lines[1], count)
        if scores != sorted(scores, reverse=True) or sum(scores) != count * (count - 1):
            raise ValueError("Недопустимые очки турнира")
        prefix = 0
        for teams, score in enumerate(scores, 1):
            check_range(score, 0, 2 * (count - 1))
            prefix += score
            if prefix > teams * (2 * count - teams - 1):
                raise ValueError("Такой турнир невозможен")
        return scores
    elif task == 8:
        vertices, edges = numbers(lines[0], 2)
        check_range(vertices, 2, 100000)
        check_range(edges, 1, 100000)
        if len(lines) != edges + 2:
            raise ValueError("Число строк не совпадает с M")
        graph = [[] for _ in range(vertices + 1)]
        for line in lines[1:-1]:
            a, b = numbers(line, 2)
            check_range(a, 1, vertices)
            check_range(b, 1, vertices)
            if a == b:
                raise ValueError("Петля в графе")
            graph[a].append(b)
            graph[b].append(a)
        start, end = numbers(lines[-1], 2)
        check_range(start, 1, vertices)
        check_range(end, 1, vertices)
        if start == end:
            raise ValueError("S и T должны различаться")
        seen, queue = {start}, [start]
        for vertex in queue:
            for next_vertex in graph[vertex]:
                if next_vertex not in seen:
                    seen.add(next_vertex)
                    queue.append(next_vertex)
        if len(seen) != vertices:
            raise ValueError("Граф не связен")
        return vertices, edges
    elif task == 9:
        if len(data) > 1_000_000:
            raise ValueError("Размер входа превышает 1 Мб")
        count = numbers(lines[0], 1)[0]
        check_range(count, 1, 10**6)
        if len(lines) != count + 1:
            raise ValueError("Неверное число строк с запросами")
        for line in lines[1:]:
            if re.fullmatch(rb"[+-]?[0-9]{1,5000}", line.strip()) is None:
                raise ValueError("В запросе ожидается целое число длиной до 5000 цифр")
    elif task == 10:
        count, x, y = numbers(lines[0], 3)
        check_range(count, 1, 90000)
        if len(lines) != count + 1:
            raise ValueError("Неверное число строк с вершинами")
        vertices = [tuple(numbers(line, 2)) for line in lines[1:]]
        check_range(x, -10**4, 10**4)
        check_range(y, -10**4, 10**4)
        for a, b in vertices:
            check_range(a, -10**4, 10**4)
            check_range(b, -10**4, 10**4)
        validate_simple_polygon(vertices)
    else:
        raise ValueError(f"Нет валидатора для задачи {task}")
    return None


def route_costs(spec, output):
    names, targets = spec
    lines = iter(output.split())
    costs = []
    current = 0
    for target in targets:
        cost = integer(next(lines, b""))
        check_range(cost, 0, len(names) // 2)
        keys = [next(lines, b"") for _ in range(cost)]
        i = 0
        while i < cost:
            key = keys[i]
            i += 1
            if key in (b"up", b"down"):
                current = (current + (1 if key == b"down" else -1)) % len(names)
            elif key == b"Alt":
                prefix = bytearray()
                while i < cost and re.fullmatch(rb"[a-z]", keys[i]):
                    prefix.extend(keys[i])
                    i += 1
                if not prefix:
                    raise ValueError("После Alt нужна хотя бы одна буква")
                for offset in range(len(names)):
                    index = (current + offset) % len(names)
                    if names[index].startswith(prefix):
                        current = index
                        break
            else:
                raise ValueError("Неизвестная клавиша")
        if current != target - 1:
            raise ValueError("Маршрут ведёт к другому файлу")
        costs.append(cost)
    if next(lines, None) is not None:
        raise ValueError("Лишний вывод после последнего маршрута")
    return costs


def tournament(scores, output):
    count = len(scores)
    lines = output.strip().splitlines()
    if len(lines) != count:
        raise ValueError("Неверный размер таблицы")
    table = [numbers(line, count) for line in lines]
    for row, entries in enumerate(table):
        if entries[row] != 0 or sum(entries) != scores[row]:
            raise ValueError("Неверная диагональ или сумма очков")
        for col, points in enumerate(entries):
            if row != col:
                check_range(points, 0, 2)
                if points + table[col][row] != 2:
                    raise ValueError("В паре встречных ячеек должно быть два очка")
    return True


def answer(task, spec, output):
    if task == 3:
        return route_costs(spec, output)
    if task == 7:
        return tournament(spec, output)
    if task in (2, 8):
        return numbers(output, 1)[0]
    return output.split()
