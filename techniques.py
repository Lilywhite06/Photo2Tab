"""Detect circled T tapping marks above recognized TAB staves."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from PIL import Image

from recognizer import Box, Measure, _connected_marks, _mark_box, _tab_grayscale


@dataclass(frozen=True, slots=True)
class _Column:
    key: tuple[int, int]
    left: int
    right: int
    center: float
    pitched: bool


_ANGLES = np.linspace(0, 2 * np.pi, 32, endpoint=False)[:, None]
_RADII = np.array([0.41, 0.44, 0.47, 0.50])
_RING_X = 0.5 + np.cos(_ANGLES) * _RADII
_RING_Y = 0.5 + np.sin(_ANGLES) * _RADII


def _has_ring(ink: np.ndarray) -> bool:
    height, width = ink.shape
    x = np.rint(_RING_X * (width - 1)).astype(int)
    y = np.rint(_RING_Y * (height - 1)).astype(int)
    # Sample the entire perimeter in several bands to allow different stroke widths.
    occupied = ink[y, x].any(axis=1).reshape(4, -1)
    return bool(np.all(occupied.sum(axis=1) >= 7))


def _has_t(ink: np.ndarray) -> bool:
    height, width = ink.shape
    y = (np.arange(height) + 0.5) / height
    x = (np.arange(width) + 0.5) / width

    cap_rows = np.flatnonzero((y >= 0.16) & (y <= 0.39))
    cap_columns = (x >= 0.30) & (x <= 0.70)
    caps = cap_rows[ink[cap_rows][:, cap_columns].mean(axis=1) >= 0.82]
    if not len(caps):
        return False

    cap = y[caps[-1]]
    above_cap = (y >= 0.16) & (y < y[caps[0]] - 0.04)
    center_columns = (x >= 0.39) & (x <= 0.61)
    if np.count_nonzero(ink[above_cap][:, center_columns].any(axis=1)) >= max(2, round(0.07 * height)):
        return False

    stem_rows = (y > max(0.35, cap + 0.04)) & (y < 0.76)
    stem_columns = np.flatnonzero(center_columns)
    shafts = stem_columns[ink[stem_rows][:, stem_columns].mean(axis=0) >= 0.83]
    if not len(shafts):
        return False

    center = (x[shafts[0]] + x[shafts[-1]]) / 2
    if not 0.43 <= center <= 0.59:
        return False
    interior = ink & ((x[None, :] - 0.5) ** 2 + (y[:, None] - 0.5) ** 2 <= 0.36 ** 2)
    below_cap = y > max(0.39, cap + 0.05)
    stem = interior[stem_rows]
    marked_rows = stem.sum(axis=1) > 0
    centers = stem[marked_rows] @ x / stem[marked_rows].sum(axis=1)
    section = max(1, len(centers) // 3)
    if abs(centers[:section].mean() - centers[-section:].mean()) > 0.065:
        return False  # A slash or a digit 7 drifts sideways through the stem area.

    # Reject a second horizontal stroke, as found in some renderings of I.
    lower = interior[below_cap]
    if lower.sum(axis=1).max() > max(4, round(0.28 * width)):
        return False
    extra = lower[:, abs(x - center) > 0.10 + 0.5 / width].sum(axis=1)
    return bool(extra.max() <= max(2, round(0.10 * width)) and extra.sum() <= max(3, 0.018 * height * width))


def _staff_columns(staff: list[tuple[int, Measure]]) -> list[_Column]:
    columns = []
    for measure_index, measure in staff:
        for column_index, notes in enumerate(measure.columns):
            if not notes:
                continue
            columns.append(_Column(
                (measure_index, column_index),
                min(note.box[0] for note in notes),
                max(note.box[2] for note in notes),
                float(np.median([(note.box[0] + note.box[2]) / 2 for note in notes])),
                any(note.confident and isinstance(note.fret, int) for note in notes),
            ))
    return columns


def _match_column(box: Box, columns: list[_Column], spacing: float) -> tuple[int, int] | None:
    if not columns:
        return None
    left, _, right, _ = box
    center = (left + right) / 2
    nearby = sorted(columns, key=lambda column: abs(column.center - center))
    nearest = nearby[0]
    distance = abs(nearest.center - center)
    if not nearest.pitched or distance > 0.44 * spacing or right <= nearest.left or left >= nearest.right:
        return None
    if len(nearby) > 1 and abs(nearby[1].center - center) - distance < 0.20 * spacing:
        return None
    return nearest.key


def find_tapping(image: Image.Image, measures: list[Measure]) -> dict[tuple[int, int], Box]:
    """Return circled T boxes keyed by zero-based measure and note-column index."""
    if not measures:
        return {}
    gray = _tab_grayscale(image)
    threshold = min(180, int(np.percentile(gray, 90)) - 40)

    staves = defaultdict(list)
    for index, measure in enumerate(measures):
        _, top, _, bottom = measure.box
        staves[top, bottom].append((index, measure))

    taps = {}
    duplicates = set()
    previous_bottom = 0
    for (top, bottom), staff in sorted(staves.items()):
        spacing = (bottom - top) / 6
        y0 = max(previous_bottom, top - round(3.25 * spacing))
        previous_bottom = max(previous_bottom, bottom)
        if spacing <= 0 or y0 >= top:
            continue
        padding = round(spacing)
        x0 = max(0, min(measure.box[0] for _, measure in staff) - padding)
        x1 = min(image.width, max(measure.box[2] for _, measure in staff) + padding)
        ink = gray[y0:top, x0:x1] <= threshold
        columns = _staff_columns(staff)
        for mark in _connected_marks(ink):
            left, upper, right, lower = _mark_box(mark)
            width, height = right - left, lower - upper
            if not (max(9, 0.65 * spacing) <= min(width, height)
                    and max(width, height) <= 1.65 * spacing
                    and 0.84 <= width / height <= 1.19):
                continue
            box = (x0 + left, y0 + upper, x0 + right, y0 + lower)
            key = _match_column(box, columns, spacing)
            if key is None or key in duplicates:
                continue
            glyph = ink[upper:lower, left:right]
            if not _has_ring(glyph) or not _has_t(glyph):
                continue
            if key in taps:
                del taps[key]
                duplicates.add(key)
            else:
                taps[key] = box
    return taps
