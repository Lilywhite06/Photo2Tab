"""Read beamed and isolated note durations from a recognized TAB staff."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rhythm_marks import RhythmMarks, _dot_boxes, read_rhythm_marks

if TYPE_CHECKING:
    from recognizer import Box, Measure, Rest, _System


@dataclass(frozen=True, slots=True)
class _Stem:
    x: int
    start: int
    end: int


def _stem_near(ink: np.ndarray, left: int, right: int, center: float, spacing: float, *, detached: bool = False) -> _Stem | None:
    from recognizer import _join_runs, _runs

    candidates = []
    for x in range(left, right):
        for start, end in _join_runs(_runs(ink[:, x]), max(1, round(spacing * 0.06))):
            length = end - start
            if detached:
                if not (0.75 * spacing <= start <= 2.1 * spacing and 0.65 * spacing <= length <= 1.35 * spacing):
                    continue
            elif start > max(2, round(spacing * 0.32)) or length < spacing * 1.05:
                continue
            candidates.append(_Stem(x, start, end))
    return max(candidates, key=lambda stem: (stem.end - stem.start, -abs(stem.x - center)), default=None)


def _side_stroke(ink: np.ndarray, stem: _Stem, spacing: float, direction: int) -> np.ndarray:
    """Return how far each row extends to one side of the end of the stem."""
    start = max(stem.start, stem.end - round(spacing * 2.7))
    offsets = np.arange(max(2, round(spacing * 0.16)), max(5, round(spacing * 1.15)) + 1)
    xs = stem.x + direction * offsets
    valid = (0 <= xs) & (xs < ink.shape[1])
    if not np.any(valid):
        return np.zeros(stem.end - start, dtype=int)
    return np.max(ink[start:stem.end, xs[valid]] * offsets[valid], axis=1)


def _is_flag(profile: np.ndarray, spacing: float) -> bool:
    # A flag extends well away from the stem, then curves back toward its tip.
    # The vertical extent rules out a beam visible at only one end of the crop.
    active = np.flatnonzero(profile >= max(3, round(spacing * 0.23)))
    if not len(active) or active[-1] - active[0] < spacing * 0.80:
        return False
    if not (spacing * 0.38 <= profile.max() <= spacing * 0.96):
        return False
    suffix = profile[active[0]:active[-1] + 1]
    if np.count_nonzero(suffix) < 0.85 * len(suffix) or len(profile) - active[-1] > spacing * 0.72:
        return False
    part = max(1, len(suffix) // 4)
    return bool(profile.max() - np.mean(suffix[-part:]) >= spacing * 0.18)


def _flag_layers(ink: np.ndarray, stem: _Stem, spacing: float, direction: int) -> int:
    from recognizer import _runs

    votes = []
    start = max(stem.start, stem.end - round(2.7 * spacing))
    for distance in range(max(3, round(0.18 * spacing)), max(4, round(0.36 * spacing)) + 1):
        x = stem.x + direction * distance
        if not 0 <= x < ink.shape[1]:
            continue
        strokes = [(a, b) for a, b in _runs(ink[start:stem.end, x]) if b - a >= 0.14 * spacing]
        if len(strokes) not in (2, 3) or stem.end - start - strokes[-1][1] > 0.76 * spacing:
            continue
        centers = [(a + b) / 2 for a, b in strokes]
        if all(0.30 * spacing <= b - a <= 0.86 * spacing for a, b in zip(centers, centers[1:])):
            votes.append(len(strokes))
    return next((layers for layers in (3, 2) if votes.count(layers) >= 2), 1)


def _unbeamed_duration(ink: np.ndarray, stem: _Stem, spacing: float) -> int | None:
    if stem.end + max(2, round(spacing * 0.12)) > len(ink):
        return None
    strokes = ((direction, _side_stroke(ink, stem, spacing, direction)) for direction in (-1, 1))
    wings = [(direction, stroke) for direction, stroke in strokes
             if np.any(stroke >= max(3, round(spacing * 0.23)))]
    if not wings:
        margin = max(3, round(spacing * 0.78))
        return 4 if margin <= stem.x < ink.shape[1] - margin else None
    if len(wings) != 1:
        return None
    direction, profile = wings[0]
    if not _is_flag(profile, spacing):
        return None
    bridge = stem.x + direction * np.arange(max(3, round(spacing * 0.24)) + 1)
    tail = max(stem.start, stem.end - round(spacing * 0.90))
    if bridge.min() >= 0 and bridge.max() < ink.shape[1] and ink[tail:stem.end, bridge].all(axis=1).any():
        return 4 << _flag_layers(ink, stem, spacing, direction)
    return None


def _circled_fret(gray: np.ndarray, column, system: _System, threshold: int) -> bool:
    spacing = system.spacing
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)[:, None]
    radii = spacing * np.array([0.77, 0.82, 0.87, 0.92, 0.97])
    circle_x, circle_y = np.cos(angles) * radii, np.sin(angles) * radii
    for note in column:
        if not isinstance(note.fret, int):
            continue
        center_x = (note.box[0] + note.box[2] - 1) / 2
        center_y = system.lines[note.string - 1].center
        for shift in (-0.07, 0, 0.07):
            x = np.rint(center_x + shift * spacing + circle_x).astype(int)
            y = np.rint(center_y + circle_y).astype(int)
            if x.min() < 0 or x.max() >= gray.shape[1] or y.min() < 0 or y.max() >= gray.shape[0]:
                continue
            rim = (gray[y, x] <= threshold).any(axis=1).reshape(4, 8)
            if np.all(rim.sum(axis=1) >= 7):
                return True
    return False


def _column_centers(measure: Measure) -> list[float]:
    return [float(np.median([(note.box[0] + note.box[2] - 1) / 2 for note in column])) for column in measure.columns]


def _read_side(
    ink: np.ndarray, gray: np.ndarray, measure: Measure, system: _System, centers: list[float],
    threshold: int, staff_edge: int, *, down: bool,
) -> tuple[tuple[int | None, ...] | None, set[int], bool, frozenset[int]]:
    from recognizer import _beam_side

    left = measure.box[0]
    spacing = system.spacing
    beamed = _beam_side(ink, measure.columns, left, staff_edge, spacing, down=down)
    values = list(beamed) if beamed is not None else [None] * len(centers)
    has_rhythm = beamed is not None
    dots = list(_dot_boxes(ink, spacing))
    dot_centers = [((a + c - 1) / 2, (b + d - 1) / 2) for a, b, c, d in dots]
    stroke_ink = ink.copy()
    for a, b, c, d in dots:
        stroke_ink[b:d, a:c] = False

    dotted = set()
    uncertain = False
    radius = max(2, round(spacing * 0.50))
    for index, (x, column) in enumerate(zip(centers, measure.columns, strict=True)):
        center = x - left
        lo = max(0, round(center) - radius)
        hi = min(ink.shape[1], round(center) + radius + 1)
        if index > 0:
            lo = max(lo, round((centers[index - 1] + x) / 2) - left)
        dot_limit = ink.shape[1]
        if index + 1 < len(centers):
            dot_limit = (x + centers[index + 1]) / 2 - left
            hi = min(hi, round(dot_limit))
        stem = _stem_near(stroke_ink, lo, hi, center, spacing)
        detached = stem is None
        if detached:
            stem = _stem_near(stroke_ink, lo, hi, center, spacing, detached=True)
        if stem is None:
            continue

        nearby = [y for dot_x, y in dot_centers if dot_x < dot_limit
                  and 0.27 * spacing <= dot_x - stem.x <= 0.78 * spacing
                  and -0.10 * spacing <= stem.end - 1 - y <= 0.88 * spacing]
        if len(nearby) == 1:
            dotted.add(index)
        elif nearby:
            uncertain = True
        if values[index] is not None:
            continue
        if not detached:
            has_rhythm = True
            values[index] = _unbeamed_duration(stroke_ink, stem, spacing)
            continue

        # Some TAB renderers draw a half note with a short, detached stem.
        # A dot at its tip confirms that the isolated stroke is a rhythm mark.
        dotted_half = (index in dotted and abs(stem.x - center) <= 0.24 * spacing
                       and stem.start >= spacing and abs(stem.end - 1 - nearby[0]) <= 0.32 * spacing)
        if dotted_half or _circled_fret(gray, column, system, threshold):
            tail = _Stem(stem.x, max(stem.start, stem.end - round(0.65 * spacing)), stem.end)
            if _unbeamed_duration(stroke_ink, tail, spacing) == 4:
                has_rhythm = True
                values[index] = 2
    beamed_indices = frozenset(index for index, value in enumerate(beamed or ()) if value is not None)
    return (tuple(values) if has_rhythm else None), dotted, uncertain, beamed_indices


def _rest_ink(staff: np.ndarray, top: int, system: _System, threshold: int) -> np.ndarray:
    ink = staff <= threshold
    for line in system.lines:
        start, end = line.top - top, line.bottom - top
        above = ink[max(0, start - 2):start].any(axis=0)
        below = ink[end:end + 2].any(axis=0)
        for y in range(start, end):
            baseline = int(np.median(staff[y]))
            if baseline <= threshold:
                ink[y] &= (staff[y] < max(0, baseline - 15)) | (above & below)
    return ink


def _is_quarter_rest(ink: np.ndarray, spacing: float) -> bool:
    height, width = ink.shape
    if not (1.55 * spacing <= height <= 2.45 * spacing and 0.48 * spacing <= width <= 1.02 * spacing):
        return False
    if not 0.22 <= ink.mean() <= 0.66:
        return False
    # The quarter rest has an upper zigzag and a lower curl. Sample the horizontal
    # position of its ink in vertical bands, independent of the staff line weight.
    rows, xs = np.nonzero(ink)
    y = (rows + 0.5) / height
    bands = [(0, 0.14), (0.24, 0.37), (0.42, 0.54), (0.79, 0.87), (0.95, 1)]
    centers = [xs[(start <= y) & (y < end)] for start, end in bands]
    if any(not len(section) for section in centers):
        return False
    start, peak, turn, curl, tip = (float(section.mean()) for section in centers)
    return peak - start >= 0.22 * width and peak - turn >= 0.13 * width and tip - curl >= 0.10 * width


@lru_cache(maxsize=1)
def _rest_templates() -> tuple[tuple[int, np.ndarray, float], ...]:
    from recognizer import _shape

    path = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts" / "seguisym.ttf"
    templates = []
    for size in (48, 75, 96):
        try:
            font = ImageFont.truetype(str(path), size)
        except OSError:
            break
        for value, symbol in ((4, "\U0001d13d"), (8, "\U0001d13e"), (16, "\U0001d13f"), (32, "\U0001d140")):
            left, top, right, bottom = font.getbbox(symbol)
            image = Image.new("L", (right - left, bottom - top))
            ImageDraw.Draw(image).text((-left, -top), symbol, 255, font=font)
            mask = np.asarray(image) >= 92
            if mask.any():
                shape, ratio = _shape(mask, mask.astype(np.uint8) * 255)
                templates.append((value, shape, ratio))
    return tuple(templates)


def _rest_value(ink: np.ndarray, spacing: float) -> int | None:
    from recognizer import _shape

    if _is_quarter_rest(ink, spacing):
        return 4
    height, width = ink.shape
    if not (0.78 * spacing <= height <= 2.85 * spacing and 0.48 * spacing <= width <= 1.42 * spacing):
        return None
    if not 0.20 <= ink.mean() <= 0.65:
        return None
    shape, ratio = _shape(ink, ink.astype(np.uint8) * 255)
    scores: dict[int, float] = {}
    for value, template, aspect in _rest_templates():
        distance = float(np.abs(template - shape).mean() + 0.12 * abs(aspect - ratio))
        scores[value] = min(distance, scores.get(value, 1.0))
    if len(scores) < 2:
        return None
    (best, value), (runner_up, _) = sorted((distance, value) for value, distance in scores.items())[:2]
    if value in (16, 32):
        limit = 0.18 if width > 1.25 * spacing else 0.25
        return value if best < limit and runner_up - best >= 0.045 else None
    return value if best < 0.18 and height <= 2.45 * spacing and width <= 1.17 * spacing else None


def rest_symbols(gray: np.ndarray, system: _System, left: int, right: int, threshold: int) -> list[tuple[int, Box]]:
    from recognizer import _connected_marks, _mark_box

    top, bottom = system.lines[0].top, system.lines[-1].bottom
    marks = _rest_ink(gray[top:bottom, left:right], top, system, threshold)
    middle = (system.lines[0].center + system.lines[-1].center) / 2
    rests = []
    for mark in _connected_marks(marks):
        x0, y0, x1, y1 = _mark_box(mark)
        if abs(top + (y0 + y1) / 2 - middle) > system.spacing * 0.94:
            continue
        duration = _rest_value(marks[y0:y1, x0:x1], system.spacing)
        if duration is not None:
            rests.append((duration, (left + x0, top + y0, left + x1, top + y1)))
    return rests


def place_rests(symbols: list[tuple[int, Box]], centers: list[float], spacing: float) -> tuple[Rest, ...]:
    rests = []
    for duration, box in symbols:
        x = (box[0] + box[2] - 1) / 2
        index = bisect_left(centers, x)
        if any(abs(neighbor - x) < spacing * 0.72 for neighbor in centers[max(0, index - 1):index + 1]):
            continue
        if any(abs(x - (other[0] + other[2] - 1) / 2) < spacing * 0.4 for _, _, other in rests):
            continue
        rests.append((index, duration, box))
    return tuple(sorted(rests, key=lambda rest: rest[2][0]))


def add_implicit_ties(
    gray: np.ndarray, system: _System, measure: Measure, background: int, *, top_limit: int, bottom_limit: int,
) -> None:
    from recognizer import DetectedNote, _beam_connects, _beamed_stem, _connected_marks, _mark_box, _slur

    spacing = system.spacing
    left, _, right, _ = measure.box
    edge = system.lines[-1].bottom
    threshold = min(173, background - 45)
    below = gray[edge:min(bottom_limit, edge + round(3 * spacing)), left:right] <= threshold
    centers = _column_centers(measure)
    radius = max(2, round(0.23 * spacing))
    inserts = []
    for index, column in enumerate(measure.columns[:-1]):
        if len(column) != 1 or not column[0].confident or not isinstance(column[0].fret, int):
            continue
        center, following = centers[index:index + 2]
        if following - center < 2.25 * spacing:
            continue
        note = column[0]
        x0 = max(left, round(center - 0.25 * spacing))
        x1 = round(min(center + 2.5 * spacing, following - 0.65 * spacing))
        y0 = max(top_limit, note.box[1] - round(1.05 * spacing))
        pixels = gray[y0:note.box[1], x0:x1]
        row_background = np.median(gray[y0:note.box[1], left:right], axis=1)
        ink = pixels <= np.minimum(threshold, row_background - 18)[:, None]
        ends = [x0 + c - 1 for a, b, c, d in map(_mark_box, _connected_marks(ink))
                if abs(x0 + a - center) <= 0.40 * spacing and _slur(ink[b:d, a:c], spacing)]
        if len(ends) != 1:
            continue
        target = ends[0] - left
        after = round(following) - left
        stem = _beamed_stem(below, max(0, target - radius), min(right - left, target + radius + 1),
                            target, round(1.10 * spacing), spacing)
        if stem is None or below[:round(0.45 * spacing), stem.x].any():
            continue
        next_stem = _beamed_stem(below, max(0, after - radius), min(right - left, after + radius + 1),
                                 after, round(0.27 * spacing), spacing)
        if next_stem is None or not _beam_connects(below, stem, next_stem, spacing):
            continue

        x = left + stem.x
        top, bottom = note.box[1], note.box[3]
        local = gray[top:bottom, x - radius:x + radius + 1]
        levels = np.median(gray[top:bottom, left:right], axis=1)
        if np.any(local <= np.minimum(threshold, levels - 18)[:, None]):
            continue
        box = (x - radius, top, x + radius + 1, bottom)
        inserts.append((index + 1, DetectedNote(note.string, note.fret, box, True, implicit_tie=True)))
    for index, note in reversed(inserts):
        measure.columns.insert(index, [note])


def read_engraved_rhythm(
    gray: np.ndarray, system: _System, measure: Measure, background: int, *, top_limit: int, bottom_limit: int,
) -> tuple[tuple[int | None, ...] | None, tuple[Rest, ...], RhythmMarks]:
    """Return note durations, ordered rests, and the marks that modify them.

    ``None`` for a column means its duration is unresolved. ``None`` for the
    whole duration tuple means no recognizable rhythm evidence was found.
    Coordinates are half-open image boxes. The input staff and measure are read-only.
    """
    left, _, right, _ = measure.box
    top, bottom = system.lines[0].top, system.lines[-1].bottom
    centers = _column_centers(measure)
    reach = round(3.8 * system.spacing)
    threshold = min(173, background - 45)
    above = gray[max(0, top_limit, top - reach):top, left:right][::-1] <= threshold
    below = gray[bottom:min(bottom_limit, bottom + reach), left:right] <= threshold
    up, up_dots, up_uncertain, up_beams = _read_side(above, gray, measure, system, centers, threshold, top, down=False)
    down, down_dots, down_uncertain, down_beams = _read_side(below, gray, measure, system, centers, threshold, bottom, down=True)
    if up is None or down is None:
        durations = up if down is None else down
    else:
        upper_only = up_beams - down_beams
        lower_only = down_beams - up_beams
        values = []
        for index, (upper, lower) in enumerate(zip(up, down, strict=True)):
            if upper is None or index in lower_only:
                values.append(lower)
            elif lower is None or upper == lower or index in upper_only:
                values.append(upper)
            else:
                values.append(None)
        durations = tuple(values)
    symbols = [(duration, box) for _, duration, box in measure.rests]
    symbols.extend(rest_symbols(gray, system, left, right, threshold))
    rests = place_rests(symbols, centers, system.spacing)
    if durations is None and rests:
        durations = (None,) * len(centers)
    marks = read_rhythm_marks(gray, system, measure, rests, background, top_limit=top_limit, bottom_limit=bottom_limit)
    return durations, rests, RhythmMarks(
        marks.dotted_notes | up_dots | down_dots, marks.dotted_rests, marks.triplets,
        marks.uncertain or up_uncertain or down_uncertain,
    )
