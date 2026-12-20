"""Phát hiện các khối văn bản dọc xếp tầng bằng mép trên của vùng OCR."""
from bisect import bisect_left, bisect_right
from math import isfinite
from statistics import median


def split_bands(polygons, **options) -> list[list[int]]:
    """Trả chỉ số gốc theo khối từ trên xuống. Không thay đổi thứ tự bên trong khối.

    Dùng bề rộng trung vị của các vùng dọc làm đơn vị gần đúng của một chữ.
    Mỗi khối cần một cụm vùng có mép trên gần thẳng hàng, trải đủ rộng.
    Một vài vùng OCR cắt qua đường chia vẫn được phép, nhưng sẽ trừ điểm.
    """
    return band_finder(polygons)(**options)


def band_finder(polygons):
    """Tính hình học một lần cho mỗi trang, dùng lại khi quét tham số."""
    boxes = []
    for i, poly in enumerate(polygons):
        xs, ys = zip(*poly)
        boxes.append((min(ys), max(ys), min(xs), max(xs), i))
    vertical = [b for b in boxes if b[1] - b[0] > 1.3 * (b[3] - b[2])]
    w = median(b[3] - b[2] for b in vertical) if vertical else 0
    width = max((b[3] for b in vertical), default=0) - min((b[2] for b in vertical), default=0)
    height = max((b[1] for b in vertical), default=0) - min((b[0] for b in vertical), default=0)
    original = [list(range(len(polygons)))] if polygons else []
    candidates, partitions = {}, {}

    def find(*, start_span=1.0, min_height=16.0, min_aspect=0.65, min_spacing=4.0,
             cross_penalty=2.0, min_support=3, min_extent=0.30, anchor=0.35):
        if not all(isfinite(x) and x > 0 for x in (start_span, min_height, min_spacing, cross_penalty)):
            raise ValueError("Thông số tách khối phải dương và hữu hạn")
        if not (0 <= anchor <= 1 and 0 <= min_extent <= 1 and 0 <= min_aspect < float("inf")):
            raise ValueError("Sai tỷ lệ hình học của khối")
        if type(min_support) is not int or min_support < 2:
            raise ValueError("Cần ít nhất hai vùng để xác định một mép khối")
        if len(vertical) < 2 * min_support or w <= 0 or width <= 0:
            return original
        # Trang thấp thường có các cột liên tục bị nhận dạng thành nhiều mảnh.
        if height < max(min_height * w, min_aspect * width):
            return original
        key = (start_span, min_support, min_extent, cross_penalty)
        if key not in candidates:
            candidates[key] = _peaks(boxes, w, width, *key)
        part = (key, min_spacing, anchor)
        if part not in partitions:
            partitions[part] = _partition(boxes, candidates[key], w, min_spacing, anchor)
        return partitions[part] or original

    return find


def _peaks(boxes, w, width, start_span, min_support, min_extent, cross_penalty):
    usable = sorted(b for b in boxes if b[1] - b[0] >= 0.8 * max(w, b[3] - b[2]))
    tops = [b[0] for b in usable]
    peaks = []
    for j, top in enumerate(tops):
        if j and top == tops[j - 1]:
            continue
        right = bisect_right(tops, top + start_span * w)
        if right - j < min_support:
            continue
        group = usable[j:right]
        extent = max(b[3] for b in group) - min(b[2] for b in group)
        if extent < min_extent * width:
            continue
        y = median(tops[j:right])
        # Trừ điểm nếu cột của khối trên còn kéo dài qua mép khối dưới.
        before = bisect_left(tops, y - start_span * w)
        crossing = sum(b[1] > y + 0.4 * w for b in usable[:before])
        support = len(group) - cross_penalty * crossing
        if support >= 0:
            peaks.append((support, extent, y))

    return peaks


def _partition(boxes, peaks, w, min_spacing, anchor):
    starts = []
    for _, _, y in sorted(peaks, reverse=True):
        if all(abs(y - prev) > min_spacing * w for prev in starts):
            starts.append(y)
    if len(starts) < 2:
        return []
    cuts = sorted(starts)[1:]
    bands = [[] for _ in starts]
    for top, bottom, _, _, index in boxes:
        bands[bisect_right(cuts, top + anchor * (bottom - top))].append(index)
    return [band for band in bands if band]
