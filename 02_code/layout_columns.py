"""Sắp thứ tự các mảnh chữ trong một khối dọc bằng đồ thị có hướng."""
import heapq
from math import isfinite
from statistics import median
from typing import NamedTuple


class _Region(NamedTuple):
    index: int
    x: float
    y: float
    width: float
    top: float
    bottom: float


def order_columns(polygons, *, column_tolerance=0.60, max_y_overlap=0.45) -> list[int]:
    """Xử lý một khối đã xác định là chữ dọc. Kết quả là các chỉ số cục bộ.

    Một đoạn rộng có thể đứng trước hoặc sau hai hàng chú giải hẹp nằm
    cạnh nhau. Tránh gom cứng các đoạn này vào chung một cột.
    """
    if not isfinite(column_tolerance) or column_tolerance < 0:
        raise ValueError("column_tolerance phải hữu hạn, không âm")
    if not 0 <= max_y_overlap <= 1:
        raise ValueError("max_y_overlap phải thuộc [0, 1]")
    regions = []
    for i, polygon in enumerate(polygons):
        xs, ys = zip(*polygon)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        regions.append(_Region(i, (left + right) / 2, (top + bottom) / 2,
                               right - left, top, bottom))
    if len(regions) < 2:
        return list(range(len(regions)))

    # Chỉ số nhỏ hơn ưu tiên vùng bên phải, hòa thì giữ thứ tự gốc.
    regions.sort(key=lambda b: -b.x)
    span = 2.5 * median(b.width for b in regions)
    successors = [[] for _ in regions]
    incoming = [0] * len(regions)
    for i, a in enumerate(regions):
        for j in range(i + 1, len(regions)):
            b = regions[j]
            dx = a.x - b.x
            if dx > span:  # Không để tiêu đề rộng ràng buộc cả trang.
                break
            if dx >= column_tolerance * (a.width + b.width) / 2 or a.y == b.y:
                continue
            overlap = min(a.bottom, b.bottom) - max(a.top, b.top)
            if overlap >= max_y_overlap * min(a.bottom - a.top, b.bottom - b.top):
                continue  # Hai dòng song song, đọc từ phải qua trái.
            # Mọi cạnh đều hướng tới tâm y lớn hơn, nên không thể có chu trình.
            first, second = (i, j) if a.y < b.y else (j, i)
            successors[first].append(second)
            incoming[second] += 1

    # Sắp xếp tô pô. Trong các mảnh đã đủ điều kiện, chọn mảnh phải nhất.
    ready = [i for i, degree in enumerate(incoming) if degree == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)
        order.append(regions[i].index)
        for j in successors[i]:
            incoming[j] -= 1
            if incoming[j] == 0:
                heapq.heappush(ready, j)
    return order
