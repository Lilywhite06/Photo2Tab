"""Read compact TAB digits from gray staff lines and separated ink shapes."""

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from recognizer import (
    Box, DetectedNote, Fret, Measure, _System, _bands, _connected_marks, _group_columns,
    _mark_box, _read_fret, _runs,
)


@dataclass(slots=True)
class _Glyph:
    box: Box
    pixels: list[tuple[int, int, int]]


def _bar_boundaries(
    gray: np.ndarray, system: _System, background: int, open_edges: tuple[bool, bool],
) -> list[tuple[int, int]]:
    top, bottom = system.lines[0].center, system.lines[-1].center
    radius = max(1, round(0.13 * system.spacing))
    threshold = min(175, background - 45)
    bars = []
    for left, right in system.bars:
        dark = gray[:, left:right] <= threshold
        first = max(0, round(top) - radius)
        last = min(len(dark), round(bottom) + radius + 1)
        reaches_top = dark[first : round(top) + radius + 1].any(axis=0)
        reaches_bottom = dark[max(0, round(bottom) - radius) : last].any(axis=0)
        if (reaches_top & reaches_bottom).any():
            bars.append((left, right))

    if bars and open_edges[0] and bars[0][0] - system.left >= system.spacing:
        bars.insert(0, (system.left, system.left))
    if bars and open_edges[1] and system.right - bars[-1][1] >= system.spacing:
        bars.append((system.right, system.right))
    return bars


def _remove_stems(ink: np.ndarray, spacing: float) -> None:
    for mark in _connected_marks(ink):
        left, top, right, bottom = _mark_box(mark)
        if right - left <= max(2, 0.26 * spacing) and bottom - top >= 1.24 * spacing:
            for row, start, end in mark:
                ink[row, start:end] = False


def _glyphs(ink: np.ndarray, center: float, spacing: float) -> list[_Glyph]:
    glyphs = []
    for mark in _connected_marks(ink):
        box = _mark_box(mark)
        left, top, right, bottom = box
        width, height = right - left, bottom - top
        if not (max(2, round(spacing * 0.18)) <= width <= spacing * 1.38):
            continue
        if not (max(3, spacing * 0.43) <= height <= round(spacing * 0.96)):
            continue
        if top == 0 and bottom == ink.shape[0]:
            continue
        if abs((top + bottom - 1) / 2 - center) > max(1, spacing * 0.16):
            continue
        glyphs.append(_Glyph(box, mark))
    return sorted(glyphs, key=lambda glyph: glyph.box[0])


def _digit_pair(first: _Glyph, second: _Glyph, spacing: float) -> bool:
    left, top, right, bottom = first.box
    next_left, next_top, next_right, next_bottom = second.box
    return (
        0 <= next_left - right <= max(1, round(spacing * 0.30))
        and abs(next_top - top) <= max(1, int(spacing * 0.10))
        and abs(next_bottom - bottom) <= max(1, int(spacing * 0.10))
        and next_right - left <= 1.38 * spacing
    )


def _fret_prefix(
    box: Box, fret: int, ink: np.ndarray, pixels: np.ndarray, spacing: float, background: int,
) -> tuple[Box, Fret] | None:
    left, top, right, bottom = box
    start = max(0, left - max(right - left + 1, round(0.60 * spacing)))
    # The leading digit may be attached to an arrow taller than the fret band.
    if not ink[:top, start:left].any():
        return None
    mask = ink[top:bottom, start:right]
    darkness = np.maximum(0, background - pixels[top:bottom, start:right].astype(np.int16)) * mask
    value = _read_fret(mask, darkness)
    if isinstance(value, int) and value >= 10 and value % 10 == fret:
        return (start + int(np.flatnonzero(mask.any(axis=0))[0]), top, right, bottom), value
    return None


def _complete_fret(
    first: _Glyph, second: _Glyph, prefix: int, ink: np.ndarray, pixels: np.ndarray, background: int,
) -> Fret | None:
    left, top, right, bottom = _pair_box(first, second)
    mask = ink[top:bottom, left:right]
    darkness = np.maximum(0, background - pixels[top:bottom, left:right].astype(np.int16)) * mask
    peak = darkness.max()
    values = set()
    for fraction in (0.0, 0.45, 0.55, 0.65, 0.75):
        core = mask & (darkness >= fraction * peak)
        value = _read_fret(core, darkness * core)
        if isinstance(value, int) and value // 10 == prefix:
            values.add(value)
    return values.pop() if len(values) == 1 else None


def _pair_box(first: _Glyph, second: _Glyph) -> Box:
    left, top, _, bottom = first.box
    _, next_top, right, next_bottom = second.box
    return left, min(top, next_top), right, max(bottom, next_bottom)


def _fret_candidates(
    glyphs: list[_Glyph], ink: np.ndarray, pixels: np.ndarray, spacing: float, background: int,
) -> Iterator[tuple[Box, Fret | None]]:
    values = [_fret(glyph, pixels, background) for glyph in glyphs]
    index = 0
    while index < len(glyphs):
        first = glyphs[index]
        fst = values[index]
        if index + 1 < len(glyphs) and _digit_pair(first, glyphs[index + 1], spacing):
            second = glyphs[index + 1]
            snd = values[index + 1]
            if isinstance(snd, int) and 0 <= snd <= 9:
                if fst in (1, 2):
                    a, b = first.box, second.box
                    value = fst * 10 + snd
                    yield (a[0], min(a[1], b[1]), b[2], max(a[3], b[3])), value if value <= 24 else None
                    index += 2
                    continue
                if fst is None:
                    recovered = _fret_prefix(second.box, snd, ink, pixels, spacing, background)
                    if recovered is not None:
                        yield recovered
                        index += 2
                        continue
            if fst in (1, 2) and snd is None:
                yield _pair_box(first, second), _complete_fret(first, second, fst, ink, pixels, background)
                index += 2
                continue
        if isinstance(fst, int) and 0 <= fst <= 9 and (index == 0 or not _digit_pair(glyphs[index - 1], first, spacing)):
            recovered = _fret_prefix(first.box, fst, ink, pixels, spacing, background)
            if recovered is not None:
                yield recovered
                index += 1
                continue
        yield first.box, fst
        index += 1


def _fret(glyph: _Glyph, pixels: np.ndarray, background: int) -> Fret | None:
    left, top, right, bottom = glyph.box
    mask = np.zeros((bottom - top, right - left), dtype=bool)
    for y, start, end in glyph.pixels:
        mask[y - top, start - left : end - left] = True
    darkness = np.maximum(0, background - pixels[top:bottom, left:right].astype(np.int16)) * mask
    peak = darkness.max()
    value = _read_fret(mask, darkness)
    if value is not None and value not in (5, 6):
        return value
    readings = [value]
    for fraction in (0.40, 0.50, 0.55, 0.60, 0.68, 0.75):
        core = mask & (darkness >= fraction * peak)
        readings.append(_read_fret(core, darkness * core))
    five, six = readings.count(5), readings.count(6)
    if five and six:
        if max(five, six) >= 2 and five != six:
            return 5 if five > six else 6
        return None
    return next((item for item in readings if item is not None), None)


def _has_nearby_stem(gray: np.ndarray, box: Box, spacing: float, background: int) -> bool:
    """Keep unreadable potential frets for review when their stem is visible."""
    left, top, right, bottom = box
    middle = (left + right) // 2
    margin = max(1, round(0.30 * spacing))
    x0, x1 = max(0, middle - margin), min(gray.shape[1], middle + margin + 1)
    reach = round(2.12 * spacing)
    gap = max(2, round(0.48 * spacing))
    threshold = min(110, background - 65)
    for region in (gray[max(0, top - reach):top, x0:x1][::-1], gray[bottom:bottom + reach, x0:x1]):
        for column in (region <= threshold).T:
            if any(start <= gap and end - start >= 1.17 * spacing for start, end in _runs(column)):
                return True
    return False


def read_engraved_staff(
    gray: np.ndarray, system: _System, background: int, *, open_edges: tuple[bool, bool],
) -> list[Measure]:
    """Read a staff using local line contrast and centered digit components.

    The flags in open_edges allow the left and right staff bounds to delimit
    cropped measures for manual review.
    """
    from engraved_rhythm import _column_centers, place_rests, rest_symbols

    bars = _bar_boundaries(gray, system, background, open_edges)
    if len(bars) < 2:
        return []

    bands = _bands(system, gray.shape[0])
    y0 = bands[0]
    pixels = gray[y0:bands[-1], system.left:system.right]
    row_background = np.median(pixels, axis=1).astype(np.int16)
    # The long gray rule is normally the median ink in its own row. Preserve
    # the darker digits crossing it while rejecting the remaining line pixels.
    threshold = np.minimum(min(185, background - 36), row_background - 18)
    ink = pixels <= threshold[:, None]
    _remove_stems(ink, system.spacing)
    measures = []
    for left_bar, right_bar in zip(bars, bars[1:]):
        left, right = left_bar[1], right_bar[0]
        if right - left < system.spacing:
            continue
        x = slice(left - system.left, right - system.left)
        measure_ink = ink[:, x].copy()
        short_rests = [symbol for symbol in rest_symbols(gray, system, left, right, min(173, background - 45))
                       if symbol[0] >= 16]
        for _, (a, b, c, d) in short_rests:
            measure_ink[b - y0:d - y0, a - left:c - left] = False
        notes = []
        for index, line in enumerate(system.lines):
            top = bands[index]
            y = slice(top - y0, bands[index + 1] - y0)
            glyphs = _glyphs(measure_ink[y], line.center - top, system.spacing)
            for (a, b, c, d), fret in _fret_candidates(glyphs, measure_ink[y], pixels[y, x], system.spacing, background):
                box = a + left, b + top, c + left, d + top
                inside_band = b > 0 and d < bands[index + 1] - top
                if fret is not None or (inside_band and _has_nearby_stem(gray, box, system.spacing, background)):
                    notes.append(DetectedNote(index + 1, fret, box, fret is not None))
        box = left_bar[0], y0, right_bar[1], bands[-1]
        measure = Measure(_group_columns(notes, system.spacing), box)
        measure.rests = place_rests(short_rests, _column_centers(measure), system.spacing)
        measures.append(measure)
    return measures
