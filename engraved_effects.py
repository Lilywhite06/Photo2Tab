"""Read technique marks in engraved TAB using the already recognized note positions."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from recognizer import Box, DetectedNote, Measure, _connected_marks, _mark_box, _runs, _shape, _slur, _tab_grayscale


@dataclass(frozen=True, slots=True)
class Technique:
    column: tuple[int, int]
    code: str
    box: Box
    string: int | None = None


@dataclass(frozen=True, slots=True)
class _Onset:
    key: tuple[int, int]
    x: float
    notes: list[DetectedNote]


@lru_cache(maxsize=2)
def _text_templates(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if kind == "legato":
        tokens = [(text, text if text in "TPH" else "") for text in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"]
    else:
        tokens = [(text, "1") for text in ("½", "1/2")]
        tokens += [(text, "2") for text in ("full", "Full", "FULL")]
        tokens += [(text, "") for text in ("¼", "1/4", "¾", "3/4", "1½", "1.5", "1", "2", "3", "H", "P", "T")]
    font_paths = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
    vectors, ratios, labels = [], [], []
    for size in (12, 15, 18, 22):
        fonts = [ImageFont.load_default(size=size)]
        for name in ("times.ttf", "georgia.ttf", "cambria.ttc", "arial.ttf"):
            try:
                fonts.append(ImageFont.truetype(str(font_paths / name), size))
            except OSError:
                continue
        for font in fonts:
            for token, label in tokens:
                left, top, right, bottom = font.getbbox(token)
                tile = Image.new("L", (right - left, bottom - top))
                ImageDraw.Draw(tile).text((-left, -top), token, fill=255, font=font)
                raster = np.asarray(tile)
                mask = raster >= 70
                if not mask.any():
                    continue
                vector, ratio = _shape(mask, raster * mask)
                vectors.append(vector)
                ratios.append(ratio)
                labels.append(label)
    return np.stack(vectors), np.array(ratios), np.array(labels)


def _read_text(ink: np.ndarray, pixels: np.ndarray, kind: str) -> str:
    if not ink.any():
        return ""
    darkness = np.where(ink, 255 - pixels, 0).astype(np.uint8)
    vector, ratio = _shape(ink, darkness)
    templates, ratios, labels = _text_templates(kind)
    scores = np.abs(templates - vector).mean(axis=1) + 0.16 * np.abs(ratios - ratio)
    best = scores.argmin()
    label = labels[best]
    if not label or scores[best] > 0.31 or scores[labels != label].min() - scores[best] < 0.012:
        return ""
    return str(label)


def _read_legato(ink: np.ndarray, pixels: np.ndarray) -> str:
    code = _read_text(ink, pixels, "legato")
    if code or not ink.any():
        return code
    darkness = 255 - pixels
    peak = darkness[ink].max()
    votes = [value for fraction in (0.45, 0.65, 0.78, 0.90)
             if (value := _read_text(ink & (darkness >= fraction * peak), pixels, "legato"))]
    return votes[0] if len(votes) >= 2 and len(set(votes)) == 1 else ""


def _pitched(onset: _Onset) -> list[DetectedNote]:
    return [note for note in onset.notes if note.confident and isinstance(note.fret, int)]


def _tone_y(note: DetectedNote) -> float:
    return (note.box[1] + note.box[3] - 1) / 2


def _match_legato(code: str, box: Box, ink: np.ndarray, origin: tuple[int, int],
                  onsets: list[_Onset], spacing: float) -> Technique | None:
    x0, y0 = origin
    x = (box[0] + box[2]) / 2
    if code == "T":
        nearby = [onset for onset in onsets if abs(onset.x - x) <= 0.48 * spacing and _pitched(onset)]
        return Technique(nearby[0].key, code, box) if len(nearby) == 1 else None

    for left, right in zip(onsets, onsets[1:]):
        gap = right.x - left.x
        if not (left.x + gap * 0.22 <= x <= right.x - gap * 0.22 and gap <= 6 * spacing):
            continue
        a = round(left.x + gap * 0.23) - x0
        b = round(right.x - gap * 0.23) - x0
        candidates = []
        for first in _pitched(left):
            for second in _pitched(right):
                if first.string != second.string or (second.fret - first.fret) * (1 if code == "H" else -1) <= 0:
                    continue
                level = min(first.box[1], second.box[1]) - y0
                slur = ink[box[3] - y0:level, a:b]
                if slur.size and slur.any(axis=0).mean() >= 0.60:
                    candidates.append(first.string)
        if len(candidates) == 1:
            return Technique(left.key, code, box, candidates[0])
    return None


def _prebend(
    arrow: np.ndarray, box: Box, origin: tuple[int, int], notes: list[tuple[_Onset, DetectedNote]], spacing: float,
) -> tuple[_Onset, DetectedNote, float] | None:
    left, top, right, _ = box
    x0, y0 = origin
    radius = max(2, round(0.24 * spacing))
    matches = []
    for onset, note in notes:
        center = round((note.box[0] + note.box[2] - 1) / 2) - x0
        a, b = max(left, center - radius) - left, min(right, center + radius + 1) - left
        if a >= b:
            continue
        shaft = arrow[:, a:b]
        rows = np.flatnonzero(shaft.any(axis=1))
        if not len(rows) or rows[0] > 0.36 * spacing:
            continue
        span = rows[-1] - rows[0] + 1
        tip_gap = note.box[1] - (y0 + top + rows[-1])
        if not (-0.10 * spacing <= tip_gap <= 0.48 * spacing and span >= 1.40 * spacing and len(rows) >= 0.80 * span):
            continue
        head = shaft[rows[0]:rows[0] + max(3, round(0.42 * spacing))]
        if head.sum(axis=1).max() < max(4, round(0.22 * spacing)):
            continue
        peak_x = left + a + float(np.median(np.nonzero(head)[1]))
        matches.append((onset, note, peak_x))
    return matches[0] if len(matches) == 1 else None


def _bend_tail(arrow: np.ndarray, box: Box, ink: np.ndarray, spacing: float) -> tuple[np.ndarray, Box] | None:
    left, top, right, bottom = box
    if right - left > 0.60 * spacing or bottom - top > 2.8 * spacing:
        return None
    shaft_x = left + float(np.median(np.nonzero(arrow[-3:])[1]))
    x0 = max(0, left - round(2.2 * spacing))
    window = ink[bottom:bottom + round(1.8 * spacing), x0:right]
    tails = []
    for mark in _connected_marks(window):
        a, b, c, d = _mark_box(mark)
        if not (b <= 0.50 * spacing and d - b >= 0.55 * spacing and c - a >= 0.78 * spacing):
            continue
        if abs(x0 + c - 1 - shaft_x) > 0.24 * spacing:
            continue
        # A rising curve runs to the right as it approaches the shaft.
        head, tail = mark[0], mark[-1]
        if (head[1] + head[2] - tail[1] - tail[2]) / 2 >= 0.48 * spacing:
            tails.append((mark, x0 + a, bottom + d))
    if len(tails) != 1:
        return None
    mark, start, end = tails[0]
    if right - start < 1.15 * spacing:
        return None
    joined = np.zeros((end - top, right - start), dtype=bool)
    joined[:arrow.shape[0], left - start:] = arrow
    for row, a, b in mark:
        joined[bottom + row - top, x0 + a - start:x0 + b - start] = True
    return joined, (start, top, right, end)


def _bend(arrow: np.ndarray, pixels: np.ndarray, ink: np.ndarray, box: Box,
          origin: tuple[int, int], onsets: list[_Onset], spacing: float) -> Technique | None:
    left, top, right, bottom = box
    height, width = arrow.shape
    if not (1.45 * spacing <= height <= 4.2 * spacing and 0.22 * spacing <= width <= 6.0 * spacing):
        return None
    x0, y0 = origin
    notes = [(onset, note) for onset in onsets for note in _pitched(onset)]
    prebend = _prebend(arrow, box, origin, notes, spacing)
    if prebend is not None:
        onset, note, peak_x = prebend
        source_y = _tone_y(note) - y0
    else:
        if width < 1.15 * spacing:
            joined = _bend_tail(arrow, box, ink, spacing)
            if joined is None:
                return None
            arrow, (left, top, right, bottom) = joined
            height, width = arrow.shape
        if height > 4.2 * spacing or arrow.mean() > 0.25:
            return None
        left_tip = np.nonzero(arrow[:, :max(2, round(spacing * 0.40))])[0]
        apex = np.nonzero(arrow[:max(2, round(spacing * 0.18))])[1]
        if not len(left_tip) or not len(apex):
            return None
        peak_x = left + float(np.median(apex))
        source_y = top + float(np.median(left_tip))
        if peak_x - left < 0.65 * spacing or source_y - top < height * 0.65:
            return None
        candidates = [(onset, note) for onset, note in notes
                      if -0.12 * spacing <= x0 + left - note.box[2] <= 1.15 * spacing
                      and abs(y0 + source_y - _tone_y(note)) <= 0.38 * spacing]
        if len(candidates) != 1:
            return None
        onset, note = candidates[0]

    y1, y2 = max(0, top - round(1.45 * spacing)), max(0, top - round(0.20 * spacing))
    amounts = set()
    for width in (0.75, 0.98, 1.10):
        a = max(0, round(peak_x - spacing * width))
        b = min(pixels.shape[1], round(peak_x + spacing * width))
        label_ink, label_pixels = ink[y1:y2, a:b], pixels[y1:y2, a:b]
        amount = _read_text(label_ink, label_pixels, "bend")
        if not amount:
            lines = [(first, last) for first, last in _runs(label_ink.any(axis=1))
                     if last - first >= 0.30 * spacing]
            if lines:
                first, last = lines[-1]
                amount = _read_text(label_ink[first:last], label_pixels[first:last], "bend")
        if amount:
            amounts.add(amount)
    if len(amounts) != 1:
        return None
    endpoint = np.nonzero(arrow[:, max(0, arrow.shape[1] - round(0.35 * spacing)):])[0]
    release = right - peak_x > 0.52 * spacing and len(endpoint) and endpoint.max() + top >= source_y - 0.46 * spacing
    suffix = ("P" if prebend is not None else "") + ("R" if release else "")
    return Technique(onset.key, f"B{amounts.pop()}{suffix}", (x0 + left, y0 + y1, x0 + right, y0 + bottom), note.string)


def _vibrato_wave(ink: np.ndarray, spacing: float) -> bool:
    height, width = ink.shape
    if width < 1.4 * spacing or not 0.16 * spacing <= height <= 0.65 * spacing:
        return False
    rows, cols = np.nonzero(ink)
    counts = np.bincount(cols, minlength=width)
    if np.count_nonzero(counts) < width * 0.85:
        return False
    centers = np.bincount(cols, weights=rows, minlength=width)[counts > 0] / counts[counts > 0]
    high = centers > np.median(centers)
    return np.count_nonzero(high[:-1] != high[1:]) >= 6


def _tie(next_onset: _Onset, previous: _Onset | None, ink: np.ndarray,
         origin: tuple[int, int], spacing: float) -> list[Technique]:
    x0, y0 = origin
    effects = []
    for note in _pitched(next_onset):
        if note.implicit_tie:
            effects.append(Technique(next_onset.key, "Tie", note.box, note.string))
            continue
        left, top, right, bottom = note.box
        a, b = max(0, left - x0 - round(0.52 * spacing)), min(ink.shape[1], right - x0 + round(0.52 * spacing))
        y = slice(max(0, top - y0 - 1), min(ink.shape[0], bottom - y0 + round(0.20 * spacing)))
        paren_left, paren_right = ink[y, a:max(a, left - x0 - 1)], ink[y, right - x0 + 1:b]
        if not all(side.size and side.any(axis=1).sum() >= spacing * 0.65 and side.mean() <= 0.60
                   for side in (paren_left, paren_right)):
            continue
        if previous is None:
            line_start = max(0, a - round(2.5 * spacing))
        else:
            same = next((n for n in _pitched(previous) if n.string == note.string and n.fret == note.fret), None)
            if same is None:
                continue
            line_start = same.box[2] - x0
        line_end = left - x0 - round(0.38 * spacing)
        center = round(_tone_y(note)) - y0
        arc = ink[max(0, center - round(0.90 * spacing)):max(0, center - 1), line_start:line_end]
        matches = arc.shape[1] >= spacing * 0.55 and arc.size and arc.any(axis=0).mean() >= 0.62
        if not matches and previous is not None:
            # A short tie arches over both fret numbers, leaving little ink in their gap.
            start = round(previous.x) - x0
            end = round(next_onset.x) - x0
            roof = min(same.box[1], top) - y0
            if spacing <= end - start <= 2.5 * spacing:
                above = ink[max(0, roof - round(0.95 * spacing)):roof, start:end]
                matches = any(right - left >= 0.75 * (end - start) and _slur(above[top:bottom, left:right], spacing)
                              for left, top, right, bottom in map(_mark_box, _connected_marks(above)))
        if matches:
            effects.append(Technique(next_onset.key, "Tie", (x0 + a, top, x0 + b, bottom), note.string))
    return effects


def _without_barlines(ink: np.ndarray, bars: list[tuple[int, Measure]], x0: int, top: int, bottom: int) -> np.ndarray:
    result = ink.copy()
    for (_, before), (_, after) in zip(bars, bars[1:]):
        left, right = after.box[0] - x0, before.box[2] - x0
        if not 0 < left < right < ink.shape[1]:
            continue
        # Keep horizontal strokes that cross a barline, allowing for a slanted approach.
        sides = ink[top - 1:bottom + 1, (left - 1, right)]
        crossing = (sides[:-2, 0] | sides[1:-1, 0] | sides[2:, 0]) & (sides[:-2, 1] | sides[1:-1, 1] | sides[2:, 1])
        result[top:bottom, left:right] &= crossing[:, None]
    return result


def find_engraved_techniques(image: Image.Image, measures: list[Measure]) -> list[Technique]:
    """Find explicit T/P/H, bends, vibrato and ties in the engraved layout."""
    staves = defaultdict(list)
    for index, measure in enumerate(measures):
        if measure.columns:
            _, top, _, bottom = measure.box
            staves[top, bottom].append((index, measure))
    if not staves:
        return []
    gray = _tab_grayscale(image)
    effects = []
    previous_bottom = 0
    for (top, bottom), bars in sorted(staves.items()):
        spacing = (bottom - top) / 6
        x0 = min(bar.box[0] for _, bar in bars)
        x1 = max(bar.box[2] for _, bar in bars)
        y0 = max(previous_bottom, top - round(4.0 * spacing), 0)
        previous_bottom = bottom
        pixels = gray[y0:bottom, x0:x1]
        row_background = np.median(pixels, axis=1)
        ink = pixels <= np.minimum(185, row_background - 28)[:, None]
        onsets = [_Onset((i, j), float(np.median([(note.box[0] + note.box[2] - 1) / 2 for note in column])), column)
                  for i, bar in bars for j, column in enumerate(bar.columns) if column]
        for index, onset in enumerate(onsets):
            effects.extend(_tie(onset, onsets[index - 1] if index else None, ink, (x0, y0), spacing))
        line_top = max(1, top - y0 + round(0.35 * spacing))
        line_bottom = min(len(ink) - 1, bottom - y0 - round(0.35 * spacing))
        marks_ink = _without_barlines(ink, bars, x0, line_top, line_bottom)
        for mark in _connected_marks(marks_ink):
            left, upper, right, lower = bounds = _mark_box(mark)
            if y0 + upper >= top:
                continue
            width, height = right - left, lower - upper
            glyph = np.zeros((height, width), dtype=bool)
            for y, start, end in mark:
                glyph[y - upper, start - left:end - left] = True
            box = (x0 + left, y0 + upper, x0 + right, y0 + lower)
            if y0 + lower <= top and _vibrato_wave(glyph, spacing):
                for onset in onsets:
                    pitched = _pitched(onset)
                    if len(pitched) == 1 and box[0] - 0.20 * spacing <= onset.x < box[2] - 0.12 * spacing:
                        effects.append(Technique(onset.key, "V", box, pitched[0].string))
            elif y0 + lower <= top and 0.47 * spacing <= height <= 0.95 * spacing and 0.31 * spacing <= width <= 0.93 * spacing:
                code = _read_legato(glyph, pixels[upper:lower, left:right])
                if code:
                    effect = _match_legato(code, box, ink, (x0, y0), onsets, spacing)
                    if effect is not None:
                        effects.append(effect)
            else:
                effect = _bend(glyph, pixels, ink, bounds, (x0, y0), onsets, spacing)
                if effect is not None:
                    effects.append(effect)
    return effects
