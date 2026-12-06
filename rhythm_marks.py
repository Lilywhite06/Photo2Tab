"""Read augmentation dots and explicit 3:2 groups from a TAB image."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recognizer import _beam_connects, _beamed_stem, _connected_marks, _mark_box, _runs, _shape

if TYPE_CHECKING:
    from recognizer import Box, Measure, _System


@dataclass(frozen=True, slots=True)
class Triplet:
    first: int
    last: int
    bracket: bool


@dataclass(frozen=True, slots=True)
class RhythmMarks:
    dotted_notes: frozenset[int] = frozenset()
    dotted_rests: frozenset[int] = frozenset()
    triplets: tuple[Triplet, ...] = ()
    uncertain: bool = False


@dataclass(frozen=True, slots=True)
class _BeatPosition:
    center: float
    boxes: tuple[Box, ...]
    note_index: int | None = None
    rest_index: int | None = None


def _beat_positions(measure: Measure, rests: Sequence[tuple[int, int, Box]]) -> list[_BeatPosition]:
    inserts = defaultdict(list)
    for index, (before, _, box) in enumerate(rests):
        inserts[before].append(_BeatPosition((box[0] + box[2] - 1) / 2, (box,), rest_index=index))
    positions: list[_BeatPosition] = []
    for index, column in enumerate(measure.columns):
        positions.extend(inserts[index])
        if column:
            boxes = tuple(note.box for note in column)
            center = float(np.median([(left + right - 1) / 2 for left, _, right, _ in boxes]))
            positions.append(_BeatPosition(center, boxes, note_index=index))
    positions.extend(inserts[len(measure.columns)])
    return positions


def measure_length(measure: Measure) -> Fraction | None:
    """Return the duration in whole notes when each beat's timing is known."""
    marks = measure.rhythm_marks or RhythmMarks()
    if measure.durations is None or marks.uncertain:
        return None
    triplets = {i for group in marks.triplets for i in range(group.first, group.last + 1)}
    total = Fraction()
    for index, beat in enumerate(_beat_positions(measure, measure.rests)):
        if beat.note_index is not None:
            base = measure.durations[beat.note_index]
            dotted = beat.note_index in marks.dotted_notes
        else:
            base = measure.rests[beat.rest_index][1]
            dotted = beat.rest_index in marks.dotted_rests
        if base is None:
            return None
        duration = Fraction(3, 2 * base) if dotted else Fraction(1, base)
        total += duration * Fraction(2, 3) if index in triplets else duration
    return total


def _dot_ink(pixels: np.ndarray, y0: int, system: _System, threshold: int) -> np.ndarray:
    ink = pixels <= threshold
    for line in system.lines:
        top, bottom = line.top - y0, line.bottom - y0
        above = ink[max(0, top - 2):top].any(axis=0)
        below = ink[bottom:bottom + 2].any(axis=0)
        for y in range(top, bottom):
            level = int(np.median(pixels[y]))
            if level <= threshold:
                ink[y] &= (pixels[y] <= level - 18) | (above & below)
    return ink


def _dot_boxes(ink: np.ndarray, spacing: float) -> Iterator[Box]:
    for mark in _connected_marks(ink):
        left, top, right, bottom = box = _mark_box(mark)
        width, height = right - left, bottom - top
        if not (max(2, round(0.08 * spacing)) <= min(width, height)
                <= max(width, height) <= max(3, round(0.35 * spacing))):
            continue
        if 0.70 <= width / height <= 1.43 and sum(end - start for _, start, end in mark) >= 0.63 * width * height:
            yield box


def _dotted_beats(
    gray: np.ndarray, system: _System, measure: Measure, beats: list[_BeatPosition], threshold: int,
) -> tuple[set[int], bool]:
    x0, y0, x1, y1 = measure.box
    spacing = system.spacing
    y0 = min(y0, system.lines[0].top)
    y1 = max(y1, system.lines[-1].bottom)
    pixels = gray[y0:y1, x0:x1]
    ink = _dot_ink(pixels, y0, system, threshold)
    matches: dict[int, list[float]] = defaultdict(list)
    uncertain = False
    for left, top, right, bottom in _dot_boxes(ink, spacing):
        if pixels[top:bottom, left:right].min() > threshold - 12:
            continue
        x, y = x0 + (left + right - 1) / 2, y0 + (top + bottom - 1) / 2
        owners = []
        for i, beat in enumerate(beats):
            if i + 1 < len(beats) and x >= (beat.center + beats[i + 1].center) / 2:
                continue
            if any(0.09 * spacing <= x - edge <= 0.78 * spacing
                   and abs(y - (upper + lower - 1) / 2) <= 0.40 * spacing
                   for _, upper, edge, lower in beat.boxes):
                owners.append(i)
        if len(owners) == 1:
            matches[owners[0]].append(y)
        elif len(owners) > 1:
            uncertain = True

    dotted = set()
    for index, ys in matches.items():
        # Different strings may each show a dot for one chord. Two dots on
        # the same string or rest are ambiguous with this single-dot model.
        ordered = sorted(ys)
        if any(b - a <= 0.32 * spacing for a, b in zip(ordered, ordered[1:])):
            uncertain = True
        else:
            dotted.add(index)
    return dotted, uncertain


@lru_cache(maxsize=1)
def _number_templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    directory = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
    shapes, ratios, is_three = [], [], []
    for size in (11, 15, 19, 24):
        fonts = [ImageFont.load_default(size=size)]
        for name in ("times.ttf", "timesi.ttf", "arial.ttf", "cambria.ttc", "georgia.ttf"):
            try:
                fonts.append(ImageFont.truetype(str(directory / name), size))
            except OSError:
                continue
        for font in fonts:
            for value in "0123456789BPS":
                left, top, right, bottom = font.getbbox(value)
                image = Image.new("L", (right - left, bottom - top))
                ImageDraw.Draw(image).text((-left, -top), value, 255, font=font)
                raster = np.asarray(image)
                mask = raster >= 66
                if not mask.any():
                    continue
                shape, ratio = _shape(mask, np.where(mask, raster, 0))
                shapes.append(shape)
                ratios.append(ratio)
                is_three.append(value == "3")
    return np.stack(shapes), np.array(ratios), np.array(is_three)


def _is_three(ink: np.ndarray, pixels: np.ndarray, background: int) -> bool:
    darkness = np.where(ink, np.maximum(0, background - pixels.astype(np.int16)), 0)
    if not darkness.max():
        return False
    shape, ratio = _shape(ink, (darkness * (255 / darkness.max())).astype(np.uint8))
    templates, ratios, three = _number_templates()
    scores = np.abs(templates - shape).mean(axis=1) + 0.14 * np.abs(ratios - ratio)
    best = scores[three].min()
    return bool(best <= 0.27 and scores[~three].min() - best >= 0.023)


def _has_hook(ink: np.ndarray, x: int, row: int, spacing: float) -> bool:
    radius = max(1, round(0.10 * spacing))
    length = max(2, round(0.18 * spacing))
    reach = max(length + 1, round(0.76 * spacing))
    pixels = ink[max(0, row - reach):row, max(0, x - radius):x + radius + 1]
    if not pixels.size:
        return False
    # Hooks run inward toward the staff and end before reaching a note stem.
    return any(end == len(pixels) and length <= end - start < reach
               for start, end in _runs(pixels.any(axis=1)))


def _bracket_spans(ink: np.ndarray, box: Box, spacing: float) -> tuple[set[tuple[int, int]], bool]:
    left, top, right, bottom = box
    center = round((top + bottom - 1) / 2)
    tolerance = max(2, round(0.38 * spacing))
    min_arm = max(4, round(0.67 * spacing))
    gap = max(2, round(0.78 * spacing))
    spans = set()
    has_bracket = False
    for y in range(max(0, center - tolerance), min(len(ink), center + tolerance + 1)):
        runs = [(a, b) for a, b in _runs(ink[y]) if b - a >= min_arm]
        pairs = [(a, b - 1) for a, b in runs if a <= left - min_arm and b >= right + min_arm]
        left_arm = next(((a, b) for a, b in reversed(runs) if 0 <= left - b <= gap), None)
        right_arm = next(((a, b) for a, b in runs if 0 <= a - right <= gap), None)
        if left_arm and right_arm:
            pairs.append((left_arm[0], right_arm[1] - 1))
        for a, b in pairs:
            starts, ends = _has_hook(ink, a, y, spacing), _has_hook(ink, b, y, spacing)
            has_bracket |= starts or ends
            if starts and ends:
                spans.add((a, b))
    return spans, has_bracket


def _nearest_beat(x: float, centers: Sequence[float], spacing: float) -> int | None:
    ordered = sorted((abs(center - x), i) for i, center in enumerate(centers))
    if not ordered or ordered[0][0] > 0.65 * spacing:
        return None
    if len(ordered) > 1 and ordered[1][0] - ordered[0][0] < 0.15 * spacing:
        return None
    return ordered[0][1]


def _beam_groups(ink: np.ndarray, beats: list[_BeatPosition], x0: int, edge: int, spacing: float, *, down: bool):
    stems = []
    padding = max(2, round(0.27 * spacing))
    for i, beat in enumerate(beats):
        if beat.note_index is None:
            continue
        box = max(beat.boxes, key=lambda box: box[3]) if down else min(beat.boxes, key=lambda box: box[1])
        left, top, right, bottom = box
        lo = max(0, left - x0 - padding)
        hi = min(ink.shape[1], right - x0 + padding)
        if i:
            lo = max(lo, round((beat.center + beats[i - 1].center) / 2) - x0)
        if i + 1 < len(beats):
            hi = min(hi, round((beat.center + beats[i + 1].center) / 2) - x0)
        protrusion = max(0, bottom - edge if down else edge - top)
        stems.append((i, _beamed_stem(ink, lo, hi, beat.center - x0, protrusion + padding, spacing)))

    active = []
    for (i, a), (j, b) in zip(stems, stems[1:]):
        if a is not None and b is not None and _beam_connects(ink, a, b, spacing):
            if not active:
                active.append((i, a))
            active.append((j, b))
        elif active:
            yield active[0], active[-1]
            active.clear()
    if active:
        yield active[0], active[-1]


def _read_side(
    pixels: np.ndarray, beats: list[_BeatPosition], x0: int, edge: int, spacing: float, background: int, threshold: int, *, down: bool,
) -> tuple[set[Triplet], bool]:
    ink = pixels <= threshold
    centers = [beat.center - x0 for beat in beats]
    numbers = []
    for mark in _connected_marks(ink):
        left, top, right, bottom = box = _mark_box(mark)
        w, h = right - left, bottom - top
        x = (left + right - 1) / 2
        if top < round(0.32 * spacing) or not centers[0] <= x <= centers[-1]:
            continue
        if not (0.34 * spacing <= h <= 1.10 * spacing and 0.20 * spacing <= w <= 0.74 * spacing and 0.37 <= w / h <= 0.92):
            continue
        glyph = ink[top:bottom, left:right]
        raster = pixels[top:bottom, left:right]
        if not down:
            glyph, raster = glyph[::-1], raster[::-1]
        if _is_three(glyph, raster, background):
            numbers.append(box)
    if not numbers:
        return set(), False

    beams = list(_beam_groups(ink, beats, x0, edge, spacing, down=down))
    groups = set()
    uncertain = False
    for box in numbers:
        left, top, right, bottom = box
        x, y = (left + right - 1) / 2, (top + bottom - 1) / 2
        spans, bracket = _bracket_spans(ink, box, spacing)
        candidates = set()
        for a, b in spans:
            first, last = _nearest_beat(a, centers, spacing), _nearest_beat(b, centers, spacing)
            if first is not None and last is not None and last - first == 2:
                candidates.add(Triplet(first, last, True))
        if not bracket:
            for (i, a), (j, b) in beams:
                if abs(x - (a.x + b.x) / 2) <= max(0.43 * spacing, 0.13 * (b.x - a.x)):
                    distance = y - (a.primary + b.primary) / 2
                    if j - i == 2 and 0.19 * spacing <= abs(distance) <= 1.36 * spacing:
                        candidates.add(Triplet(i, j, False))
        if len(candidates) == 1:
            groups.add(candidates.pop())
        elif bracket or bottom - top <= 0.91 * spacing:
            uncertain = True
    return groups, uncertain


def read_rhythm_marks(
    gray: np.ndarray, system: _System, measure: Measure, rests: Sequence[tuple[int, int, Box]], background: int,
    *, top_limit: int, bottom_limit: int,
) -> RhythmMarks:
    """Read dots by note/rest index and triplets by inclusive combined beat indices."""
    beats = _beat_positions(measure, rests)
    if not beats:
        return RhythmMarks()
    threshold = min(173, background - 45)
    dotted, uncertain = _dotted_beats(gray, system, measure, beats, threshold)
    notes = frozenset(beats[i].note_index for i in dotted if beats[i].note_index is not None)
    rests_with_dots = frozenset(beats[i].rest_index for i in dotted if beats[i].rest_index is not None)
    if len(beats) < 2:
        return RhythmMarks(notes, rests_with_dots, uncertain=uncertain)

    left, _, right, _ = measure.box
    top, bottom = system.lines[0].top, system.lines[-1].bottom
    reach = round(5.8 * system.spacing)
    above = gray[max(0, top_limit, top - reach):top, left:right][::-1]
    below = gray[bottom:min(bottom_limit, bottom + reach), left:right]
    up, uncertain_up = _read_side(above, beats, left, top, system.spacing, background, threshold, down=False)
    down, uncertain_down = _read_side(below, beats, left, bottom, system.spacing, background, threshold, down=True)
    spans = {}
    for group in up | down:
        key = group.first, group.last
        spans[key] = spans.get(key, False) or group.bracket
    ambiguous = {span for span in spans if any(span != other and span[0] <= other[1] and other[0] <= span[1] for other in spans)}
    triplets = tuple(Triplet(a, b, spans[a, b]) for a, b in sorted(spans.keys() - ambiguous))
    return RhythmMarks(notes, rests_with_dots, triplets, uncertain or uncertain_up or uncertain_down or bool(ambiguous))
