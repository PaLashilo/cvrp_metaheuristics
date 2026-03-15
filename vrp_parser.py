"""
Парсер для задач CVRP в формате TSPLIB.
Поддерживает EUC_2D и EXPLICIT (LOWER_ROW) форматы.
"""

import re
import os
import numpy as np
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class CVRPInstance:
    """Экземпляр задачи CVRP."""
    name: str
    dimension: int          # Всего вершин (депо + клиенты)
    capacity: int           # Грузоподъёмность транспорта
    n_vehicles: int         # Минимальное число транспортных средств
    depot: int              # Индекс депо (0-based)
    demands: np.ndarray     # Спрос каждой вершины, shape (dimension,)
    dist_matrix: np.ndarray # Матрица расстояний, shape (dimension, dimension)
    coords: Optional[np.ndarray] = None  # Координаты вершин (для EUC_2D)
    bks_cost: Optional[int] = None       # Лучшее известное решение (BKS)
    set_type: str = ""                   # Тип набора: E, F, M, P

    @property
    def n_customers(self) -> int:
        return self.dimension - 1

    @property
    def customers(self) -> List[int]:
        return [i for i in range(self.dimension) if i != self.depot]


def _extract(pattern: str, text: str, default: str = None) -> str:
    """Извлечь значение по regex-паттерну."""
    m = re.search(pattern, text)
    if m:
        return m.group(1).strip()
    if default is not None:
        return default
    raise ValueError(f"Паттерн не найден: {pattern}")


def _extract_section(content: str, section_name: str,
                     terminators: List[str]) -> str:
    """Извлечь текстовое содержимое секции."""
    pattern = section_name + r'\s*\n'
    m = re.search(pattern, content)
    if not m:
        return ""
    start = m.end()
    end = len(content)
    for term in terminators:
        t = re.search(r'\n\s*' + term, content[start:])
        if t:
            end = min(end, start + t.start())
    return content[start:end]


def parse_vrp(filepath: str) -> CVRPInstance:
    """Прочитать .vrp файл в формате TSPLIB."""
    with open(filepath, 'r') as f:
        content = f.read()

    # --- Метаданные ---
    name = _extract(r'NAME\s*:\s*(.+)', content)
    comment = _extract(r'COMMENT\s*:\s*(.+)', content, default="")
    dimension = int(_extract(r'DIMENSION\s*:\s*(\d+)', content))
    capacity = int(_extract(r'CAPACITY\s*:\s*(\d+)', content))
    edge_type = _extract(r'EDGE_WEIGHT_TYPE\s*:\s*(\S+)', content)

    # BKS из комментария
    bks_match = re.search(r'(?:Optimal|Best)\s+value\s*:\s*(\d+)', comment, re.IGNORECASE)
    bks_cost = int(bks_match.group(1)) if bks_match else None

    # Число ТС из комментария
    trucks_match = re.search(r'(?:trucks|vehicle)\s*:\s*(\d+)', comment, re.IGNORECASE)
    n_vehicles = int(trucks_match.group(1)) if trucks_match else 0

    # Тип набора из имени файла
    basename = os.path.basename(filepath)
    set_type = basename.split('-')[0] if '-' in basename else ""

    # --- Спрос ---
    demands = np.zeros(dimension, dtype=int)
    demand_text = _extract_section(content, 'DEMAND_SECTION',
                                   ['DEPOT_SECTION', 'EOF'])
    for line in demand_text.strip().split('\n'):
        parts = line.split()
        if len(parts) >= 2:
            idx = int(parts[0]) - 1  # 0-based
            demands[idx] = int(parts[1])

    # --- Депо ---
    depot_text = _extract_section(content, 'DEPOT_SECTION', ['EOF'])
    depot_lines = [l.strip() for l in depot_text.strip().split('\n') if l.strip() and l.strip() != '-1']
    depot = int(depot_lines[0]) - 1 if depot_lines else 0

    # --- Матрица расстояний ---
    coords = None
    dist_matrix = np.zeros((dimension, dimension))

    if edge_type == 'EUC_2D':
        coords = np.zeros((dimension, 2))
        coord_text = _extract_section(content, 'NODE_COORD_SECTION',
                                      ['DEMAND_SECTION', 'EDGE_WEIGHT_SECTION',
                                       'DISPLAY_DATA_SECTION', 'EOF'])
        for line in coord_text.strip().split('\n'):
            parts = line.split()
            if len(parts) >= 3:
                idx = int(parts[0]) - 1
                coords[idx] = [float(parts[1]), float(parts[2])]

        # Векторизованное вычисление евклидовых расстояний (TSPLIB nint)
        diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
        dist_matrix = np.round(np.sqrt(np.sum(diff ** 2, axis=2))).astype(int)

    elif edge_type == 'EXPLICIT':
        edge_format = _extract(r'EDGE_WEIGHT_FORMAT\s*:\s*(\S+)', content, default='LOWER_ROW')
        weight_text = _extract_section(content, 'EDGE_WEIGHT_SECTION',
                                       ['DEMAND_SECTION', 'DISPLAY_DATA_SECTION',
                                        'NODE_COORD_SECTION', 'EOF'])
        values = list(map(int, weight_text.split()))

        if edge_format == 'LOWER_ROW':
            idx = 0
            for i in range(1, dimension):
                for j in range(i):
                    dist_matrix[i, j] = values[idx]
                    dist_matrix[j, i] = values[idx]
                    idx += 1
        elif edge_format == 'LOWER_DIAG_ROW':
            idx = 0
            for i in range(dimension):
                for j in range(i + 1):
                    dist_matrix[i, j] = values[idx]
                    dist_matrix[j, i] = values[idx]
                    idx += 1
        elif edge_format == 'FULL_MATRIX':
            dist_matrix = np.array(values[:dimension * dimension]).reshape(dimension, dimension)
        else:
            raise ValueError(f"Неподдерживаемый формат рёбер: {edge_format}")
    else:
        raise ValueError(f"Неподдерживаемый тип рёбер: {edge_type}")

    return CVRPInstance(
        name=name, dimension=dimension, capacity=capacity,
        n_vehicles=n_vehicles, depot=depot, demands=demands,
        dist_matrix=dist_matrix, coords=coords, bks_cost=bks_cost,
        set_type=set_type
    )


def parse_sol(filepath: str) -> Tuple[List[List[int]], Optional[int]]:
    """Прочитать .sol файл. Возвращает маршруты (0-based) и стоимость."""
    with open(filepath, 'r') as f:
        content = f.read()

    routes = []
    for m in re.finditer(r'Route\s*#\d+\s*:\s*([\d\s]+)', content):
        route = [int(x) for x in m.group(1).split()]
        routes.append(route)

    cost_match = re.search(r'[Cc]ost\s+(\d+)', content)
    cost = int(cost_match.group(1)) if cost_match else None

    return routes, cost


def load_all_instances(data_dir: str,
                       sets: List[str] = None) -> List[CVRPInstance]:
    """Загрузить все инстансы из директории data/ (поддиректории E, F, M, P)."""
    if sets is None:
        sets = ['E', 'F', 'M', 'P']

    instances = []
    for set_name in sets:
        set_dir = os.path.join(data_dir, set_name)
        if not os.path.isdir(set_dir):
            continue
        for fname in sorted(os.listdir(set_dir)):
            if not fname.endswith('.vrp'):
                continue
            vrp_path = os.path.join(set_dir, fname)
            sol_path = vrp_path.replace('.vrp', '.sol')

            instance = parse_vrp(vrp_path)

            # BKS из .sol файла (если нет в комментарии)
            if os.path.exists(sol_path):
                _, sol_cost = parse_sol(sol_path)
                if sol_cost is not None and instance.bks_cost is None:
                    instance.bks_cost = sol_cost

            instances.append(instance)

    return instances
