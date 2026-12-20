"""Ước lượng thứ tự đọc từ các đa giác do PP-OCRv6 dự đoán."""

from math import isfinite
from statistics import median
from typing import NamedTuple, Sequence

from layout_bands import split_bands
from layout_columns import order_columns


def order_indices(polygons, *, algorithm="legacy", **options):
    """Mỗi vùng xuất hiện đúng một lần. Chỉ dựa vào hình học của đầu ra OCR."""
    if algorithm == "legacy":
        return legacy_order(polygons, **options)
    if algorithm != "aligned_graph":
        raise ValueError(f"Thuật toán thứ tự đọc không hợp lệ: {algorithm}")
    return aligned_graph(polygons, **options)


def aligned_graph(polygons, *, bands, columns):
    groups = split_bands(polygons, **bands)
    if not groups:
        return order_columns([], **columns)
    result = []
    for group in groups:
        local = order_columns([polygons[i] for i in group], **columns)
        result.extend(group[i] for i in local)
    if sorted(result) != list(range(len(polygons))):
        raise ValueError("Thứ tự đọc phải là hoán vị của tất cả vùng OCR")
    return result


class _Box(NamedTuple):
    index: int
    center_x: float
    top: float
    width: float
    height: float


def legacy_order(
    polygons: Sequence[Sequence[Sequence[float]]],
    *,
    min_vertical_share: float = 0.55,
    vertical_ratio: float = 1.5,
    column_tolerance: float = 0.55,
    band_gap_factor: float | None = None,
) -> list[int]:
    """Trả về hoán vị chỉ số để ghép văn bản, giữ nguyên chữ trong từng vùng.

    Chỉ đổi thứ tự khi vùng dọc chiếm đủ tỷ lệ tổng diện tích hộp bao.
    Khi bật band_gap_factor, tách khối từ trên xuống trước khi gom cột.
    Trong mỗi khối, giữ nguyên vị trí các dòng ngang rõ rệt (ví dụ tiêu đề).
    Vùng gần vuông có thể là một chữ đứng riêng nên vẫn được ghép vào cột.
    """
    if not 0 <= min_vertical_share <= 1:
        raise ValueError("min_vertical_share phải thuộc [0, 1]")
    if not isfinite(vertical_ratio) or vertical_ratio <= 1:
        raise ValueError("vertical_ratio phải hữu hạn và lớn hơn 1")
    if not isfinite(column_tolerance) or column_tolerance < 0:
        raise ValueError("column_tolerance phải hữu hạn và không âm")
    if band_gap_factor is not None and (not isfinite(band_gap_factor) or band_gap_factor <= 0):
        raise ValueError("band_gap_factor phải dương và hữu hạn")

    boxes = []
    for i, polygon in enumerate(polygons):
        xs, ys = zip(*polygon)
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        boxes.append(_Box(i, (left + right) / 2, top, right - left, bottom - top))

    order = list(range(len(boxes)))
    vertical = [b for b in boxes if b.height >= vertical_ratio * b.width]
    vertical_area = sum(b.width * b.height for b in vertical)
    total_area = sum(b.width * b.height for b in boxes)
    if not vertical or vertical_area < min_vertical_share * total_area:
        return order

    typical_width = median(b.width for b in vertical)
    if band_gap_factor is not None:
        # Không trộn các cột trùng x ở hai khối nằm trên và dưới khoảng trắng.
        bands: list[list[_Box]] = []
        bottom = -float("inf")
        for b in sorted(boxes, key=lambda box: box.top):
            if b.top - bottom >= band_gap_factor * typical_width:
                bands.append([])
            bands[-1].append(b)
            bottom = max(bottom, b.top + b.height)
        # Một tiêu đề hoặc số trang đứng riêng chưa đủ bằng chứng để chia khối.
        if len(bands) > 1 and all(sum(b.height >= vertical_ratio * b.width for b in band) >= 3
                                  for band in bands):
            result = []
            for band in bands:
                ids = sorted(b.index for b in band)
                local = legacy_order([polygons[i] for i in ids], min_vertical_share=min_vertical_share,
                                      vertical_ratio=vertical_ratio, column_tolerance=column_tolerance)
                result.extend(ids[i] for i in local)
            return result

    # Dùng bề rộng trung vị để ngưỡng gom cột thích ứng theo độ phân giải.
    tolerance = column_tolerance * typical_width
    movable = [b for b in boxes if b.width < vertical_ratio * b.height]
    columns: list[list[_Box]] = []
    for box in sorted(movable, key=lambda b: -b.center_x):
        # So với tâm ngoài cùng bên phải để các mảnh lệch dần không nối hai cột.
        if not columns or columns[-1][0].center_x - box.center_x > tolerance:
            columns.append([])
        columns[-1].append(box)

    indices = [
        b.index
        for column in columns
        for b in sorted(column, key=lambda b: (b.top, b.index))
    ]
    for slot, index in zip(movable, indices):
        order[slot.index] = index
    return order
