"""
Гибридный генетический алгоритм (ГА) для задачи CVRP.

Реализация:
  - Хромосома = перестановка клиентов (giant-tour), деление на маршруты
    через процедуру Split (Prins, 2004).
  - Инициализация: ближайший сосед + случайные перестановки.
  - Селекция: бинарный турнир.
  - Кроссовер: Order Crossover (OX).
  - Мутация: 2-opt внутри маршрутов + swap между маршрутами.
  - Локальный поиск (2-opt, or-opt) применяется к лучшим особям.
  - Критерий остановки: макс. поколений ИЛИ стагнация (без улучшения).
"""

import numpy as np
import time
from typing import List, Tuple, Optional
from dataclasses import dataclass
from vrp_parser import CVRPInstance


# =============================================================================
#  Вспомогательные функции
# =============================================================================

def route_distance(route: List[int], dist: np.ndarray, depot: int) -> int:
    """Длина одного маршрута (депо -> клиенты -> депо)."""
    if not route:
        return 0
    d = dist[depot, route[0]]
    for i in range(len(route) - 1):
        d += dist[route[i], route[i + 1]]
    d += dist[route[-1], depot]
    return int(d)


def total_cost(routes: List[List[int]], dist: np.ndarray, depot: int) -> int:
    """Суммарная стоимость всех маршрутов."""
    return sum(route_distance(r, dist, depot) for r in routes)


# =============================================================================
#  Split (Prins 2004) — декомпозиция гигант-тура на маршруты
# =============================================================================

def split(perm: np.ndarray, inst: CVRPInstance) -> List[List[int]]:
    """
    Оптимальное разбиение перестановки клиентов на маршруты
    с учётом ограничения грузоподъёмности (алгоритм Принса).

    perm: перестановка клиентов (0-based индексы, БЕЗ депо)
    """
    n = len(perm)
    dist = inst.dist_matrix
    depot = inst.depot
    cap = inst.capacity
    demands = inst.demands

    INF = float('inf')
    V = [INF] * (n + 1)
    V[0] = 0
    pred = [-1] * (n + 1)

    for i in range(n):
        load = 0
        cost = 0
        j = i
        while j < n:
            cj = perm[j]
            load += demands[cj]
            if load > cap:
                break
            if j == i:
                cost = dist[depot, cj] + dist[cj, depot]
            else:
                cp = perm[j - 1]
                cost += -dist[cp, depot] + dist[cp, cj] + dist[cj, depot]

            new_val = V[i] + cost
            if new_val < V[j + 1]:
                V[j + 1] = new_val
                pred[j + 1] = i
            j += 1

    # Восстановление маршрутов
    routes = []
    idx = n
    while idx > 0:
        start = pred[idx]
        routes.append(list(perm[start:idx]))
        idx = start
    routes.reverse()
    return routes


# =============================================================================
#  Инициализация популяции
# =============================================================================

def nearest_neighbor_perm(inst: CVRPInstance) -> np.ndarray:
    """Жадная перестановка (ближайший сосед) всех клиентов."""
    visited = set()
    perm = []
    current = inst.depot
    customers = inst.customers

    for _ in range(inst.n_customers):
        best_d = float('inf')
        best_c = -1
        for c in customers:
            if c not in visited:
                d = inst.dist_matrix[current, c]
                if d < best_d:
                    best_d = d
                    best_c = c
        perm.append(best_c)
        visited.add(best_c)
        current = best_c

    return np.array(perm)


def init_population(inst: CVRPInstance, pop_size: int) -> List[np.ndarray]:
    """Инициализация популяции: 1 жадная + остальные случайные."""
    population = []
    # Жадная особь
    nn_perm = nearest_neighbor_perm(inst)
    population.append(nn_perm.copy())

    # Случайные перестановки
    customers = np.array(inst.customers)
    for _ in range(pop_size - 1):
        perm = customers.copy()
        np.random.shuffle(perm)
        population.append(perm)

    return population


# =============================================================================
#  Генетические операторы
# =============================================================================

def ox_crossover(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Order Crossover (OX)."""
    n = len(p1)
    a, b = sorted(np.random.choice(n, 2, replace=False))
    child = np.full(n, -1, dtype=int)
    child[a:b + 1] = p1[a:b + 1]

    segment_set = set(child[a:b + 1])
    pos = (b + 1) % n
    for i in range(n):
        gene = p2[(b + 1 + i) % n]
        if gene not in segment_set:
            child[pos] = gene
            pos = (pos + 1) % n

    return child


def mutate_swap(perm: np.ndarray, prob: float = 0.1) -> np.ndarray:
    """Мутация: обмен двух случайных позиций."""
    perm = perm.copy()
    if np.random.random() < prob:
        i, j = np.random.choice(len(perm), 2, replace=False)
        perm[i], perm[j] = perm[j], perm[i]
    return perm


def mutate_inversion(perm: np.ndarray, prob: float = 0.1) -> np.ndarray:
    """Мутация: инверсия подпоследовательности."""
    perm = perm.copy()
    if np.random.random() < prob:
        i, j = sorted(np.random.choice(len(perm), 2, replace=False))
        perm[i:j + 1] = perm[i:j + 1][::-1]
    return perm


def tournament_select(fitness: np.ndarray, k: int = 3) -> int:
    """Турнирная селекция (минимизация)."""
    candidates = np.random.choice(len(fitness), k, replace=False)
    return candidates[np.argmin(fitness[candidates])]


# =============================================================================
#  Локальный поиск (2-opt внутри маршрутов)
# =============================================================================

def two_opt_route(route: List[int], dist: np.ndarray, depot: int) -> List[int]:
    """2-opt улучшение одного маршрута."""
    improved = True
    route = list(route)
    while improved:
        improved = False
        for i in range(len(route) - 1):
            for j in range(i + 2, len(route)):
                ni = depot if i == 0 else route[i - 1]
                nj_next = depot if j == len(route) - 1 else route[j + 1]

                old = dist[ni, route[i]] + dist[route[j], nj_next]
                new = dist[ni, route[j]] + dist[route[i], nj_next]

                if new < old:
                    route[i:j + 1] = route[i:j + 1][::-1]
                    improved = True
    return route


def local_search(routes: List[List[int]], inst: CVRPInstance) -> List[List[int]]:
    """2-opt для каждого маршрута."""
    return [two_opt_route(r, inst.dist_matrix, inst.depot) for r in routes]


def or_opt_route(route: List[int], dist: np.ndarray, depot: int) -> List[int]:
    """Or-opt: перемещение подпоследовательностей длины 1, 2, 3."""
    route = list(route)
    n = len(route)
    improved = True
    while improved:
        improved = False
        for seg_len in [1, 2, 3]:
            for i in range(n - seg_len + 1):
                for j in range(n):
                    if j >= i and j <= i + seg_len:
                        continue
                    # Удаляем сегмент [i:i+seg_len] и вставляем после j
                    new_route = route[:i] + route[i + seg_len:]
                    insert_pos = j if j < i else j - seg_len
                    seg = route[i:i + seg_len]
                    new_route = new_route[:insert_pos + 1] + seg + new_route[insert_pos + 1:]

                    old_cost = route_distance(route, dist, depot)
                    new_cost = route_distance(new_route, dist, depot)
                    if new_cost < old_cost:
                        route = new_route
                        n = len(route)
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break
    return route


def enhanced_local_search(routes: List[List[int]],
                          inst: CVRPInstance) -> List[List[int]]:
    """2-opt + or-opt для каждого маршрута."""
    result = []
    for r in routes:
        r = two_opt_route(r, inst.dist_matrix, inst.depot)
        r = or_opt_route(r, inst.dist_matrix, inst.depot)
        result.append(r)
    return result


# =============================================================================
#  Межмаршрутный обмен (relocate)
# =============================================================================

def inter_route_relocate(routes: List[List[int]],
                         inst: CVRPInstance) -> List[List[int]]:
    """Перемещение одного клиента между маршрутами."""
    dist = inst.dist_matrix
    depot = inst.depot
    demands = inst.demands
    cap = inst.capacity

    routes = [list(r) for r in routes]
    improved = True
    while improved:
        improved = False
        for ri in range(len(routes)):
            for ci_idx in range(len(routes[ri])):
                c = routes[ri][ci_idx]
                for rj in range(len(routes)):
                    if ri == rj:
                        continue
                    # Проверяем грузоподъёмность
                    load_rj = sum(demands[x] for x in routes[rj])
                    if load_rj + demands[c] > cap:
                        continue

                    old_cost = (route_distance(routes[ri], dist, depot) +
                                route_distance(routes[rj], dist, depot))

                    # Удаляем из ri
                    new_ri = routes[ri][:ci_idx] + routes[ri][ci_idx + 1:]

                    # Вставляем в лучшую позицию rj
                    best_pos = 0
                    best_rj_cost = float('inf')
                    for pos in range(len(routes[rj]) + 1):
                        new_rj = routes[rj][:pos] + [c] + routes[rj][pos:]
                        cost_rj = route_distance(new_rj, dist, depot)
                        if cost_rj < best_rj_cost:
                            best_rj_cost = cost_rj
                            best_pos = pos

                    new_rj = routes[rj][:best_pos] + [c] + routes[rj][best_pos:]
                    new_cost = (route_distance(new_ri, dist, depot) + best_rj_cost)

                    if new_cost < old_cost - 1:
                        routes[ri] = new_ri
                        routes[rj] = new_rj
                        improved = True
                        break
                if improved:
                    break
            if improved:
                break

    # Убираем пустые маршруты
    routes = [r for r in routes if len(r) > 0]
    return routes


# =============================================================================
#  Основной ГА
# =============================================================================

@dataclass
class GAParams:
    """Параметры генетического алгоритма."""
    pop_size: int = 80 # Размер популяции
    n_generations: int = 300 # Количество поколений
    elite_size: int = 5 # Сколько лучших решений переносятся в следующее поколение без изменений
    cx_prob: float = 0.85 # Вероятность применения кроссовера
    mut_swap_prob: float = 0.15 # Вероятность мутации swap
    mut_inv_prob: float = 0.15 # Вероятность мутации inversion
    tournament_k: int = 3   # Размер турнира для селекции
    ls_rate: float = 0.3      # доля популяции, к которой применяется ЛП
    stagnation_limit: int = 50  # поколений без улучшения → стоп


@dataclass
class GAResult:
    """Результат работы ГА."""
    best_routes: List[List[int]]
    best_cost: int
    bks_cost: Optional[int]
    gap_pct: Optional[float]
    elapsed_sec: float
    n_generations_run: int
    cost_history: List[int]
    instance_name: str


def solve_cvrp_ga(inst: CVRPInstance,
                  params: GAParams = None,
                  verbose: bool = False) -> GAResult:
    """
    Решить задачу CVRP гибридным генетическим алгоритмом.
    """
    if params is None:
        params = GAParams()

    t0 = time.time()

    # Инициализация
    population = init_population(inst, params.pop_size)

    # Оценка fitness
    def evaluate(perm: np.ndarray) -> Tuple[int, List[List[int]]]:
        routes = split(perm, inst)
        cost = total_cost(routes, inst.dist_matrix, inst.depot)
        return cost, routes

    fitness = np.zeros(params.pop_size, dtype=int)
    all_routes = [None] * params.pop_size
    for i, perm in enumerate(population):
        fitness[i], all_routes[i] = evaluate(perm)

    # Лучший
    best_idx = np.argmin(fitness)
    best_cost = fitness[best_idx]
    best_routes = all_routes[best_idx]
    best_perm = population[best_idx].copy()

    cost_history = [best_cost]
    stag_counter = 0

    for gen in range(params.n_generations):
        new_population = []

        # Элитизм: сохраняем лучших
        sorted_idx = np.argsort(fitness)
        for ei in range(params.elite_size):
            new_population.append(population[sorted_idx[ei]].copy())

        # Генерация потомков
        while len(new_population) < params.pop_size:
            # Селекция
            p1_idx = tournament_select(fitness, params.tournament_k)
            p2_idx = tournament_select(fitness, params.tournament_k)

            # Кроссовер
            if np.random.random() < params.cx_prob:
                child = ox_crossover(population[p1_idx], population[p2_idx])
            else:
                child = population[p1_idx].copy()

            # Мутация
            child = mutate_swap(child, params.mut_swap_prob)
            child = mutate_inversion(child, params.mut_inv_prob)

            new_population.append(child)

        population = new_population[:params.pop_size]

        # Оценка
        for i, perm in enumerate(population):
            fitness[i], all_routes[i] = evaluate(perm)

        # Локальный поиск для топовых особей
        n_ls = max(1, int(params.pop_size * params.ls_rate))
        ls_idx = np.argsort(fitness)[:n_ls]
        for i in ls_idx:
            improved_routes = local_search(all_routes[i], inst)
            new_cost = total_cost(improved_routes, inst.dist_matrix, inst.depot)
            if new_cost < fitness[i]:
                fitness[i] = new_cost
                all_routes[i] = improved_routes
                # Обновляем пerm из маршрутов
                flat = []
                for r in improved_routes:
                    flat.extend(r)
                population[i] = np.array(flat)

        # Обновляем лучшее решение
        gen_best_idx = np.argmin(fitness)
        gen_best_cost = fitness[gen_best_idx]

        if gen_best_cost < best_cost:
            best_cost = gen_best_cost
            best_routes = all_routes[gen_best_idx]
            best_perm = population[gen_best_idx].copy()
            stag_counter = 0
        else:
            stag_counter += 1

        cost_history.append(best_cost)

        if verbose and (gen + 1) % 50 == 0:
            elapsed = time.time() - t0
            print(f"  Gen {gen + 1:4d}/{params.n_generations}  "
                  f"best={best_cost}  avg={np.mean(fitness):.0f}  "
                  f"time={elapsed:.1f}s")

        # Критерий остановки: стагнация
        if stag_counter >= params.stagnation_limit:
            if verbose:
                print(f"  ⚡ Остановка: стагнация ({params.stagnation_limit} поколений)")
            break

    # Финальный усиленный ЛП для лучшего решения
    best_routes = enhanced_local_search(best_routes, inst)
    best_routes = inter_route_relocate(best_routes, inst)
    best_cost = total_cost(best_routes, inst.dist_matrix, inst.depot)
    cost_history.append(best_cost)

    elapsed = time.time() - t0

    gap_pct = None
    if inst.bks_cost and inst.bks_cost > 0:
        gap_pct = (best_cost - inst.bks_cost) / inst.bks_cost * 100

    return GAResult(
        best_routes=best_routes,
        best_cost=best_cost,
        bks_cost=inst.bks_cost,
        gap_pct=gap_pct,
        elapsed_sec=elapsed,
        n_generations_run=gen + 1 if stag_counter >= params.stagnation_limit else params.n_generations,
        cost_history=cost_history,
        instance_name=inst.name
    )


def adaptive_params(inst: CVRPInstance) -> GAParams:
    """
    Адаптивные параметры ГА в зависимости от размерности задачи.
    """
    n = inst.n_customers

    if n <= 30:
        return GAParams(
            pop_size=60, n_generations=200, elite_size=4,
            cx_prob=0.9, mut_swap_prob=0.2, mut_inv_prob=0.2,
            tournament_k=3, ls_rate=0.4, stagnation_limit=40
        )
    elif n <= 80:
        return GAParams(
            pop_size=80, n_generations=300, elite_size=5,
            cx_prob=0.85, mut_swap_prob=0.15, mut_inv_prob=0.15,
            tournament_k=3, ls_rate=0.25, stagnation_limit=50
        )
    elif n <= 150:
        return GAParams(
            pop_size=100, n_generations=400, elite_size=6,
            cx_prob=0.85, mut_swap_prob=0.12, mut_inv_prob=0.12,
            tournament_k=4, ls_rate=0.15, stagnation_limit=60
        )
    else:
        return GAParams(
            pop_size=120, n_generations=500, elite_size=8,
            cx_prob=0.8, mut_swap_prob=0.1, mut_inv_prob=0.1,
            tournament_k=5, ls_rate=0.1, stagnation_limit=80
        )
