"""Read fret positions from six-string TAB screenshots."""

import os
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from math import log
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

if TYPE_CHECKING:
    from rhythm_marks import RhythmMarks

# Pixel coordinates follow Pillow's (left, top, right, bottom) convention.
Box = tuple[int, int, int, int]
Fret = int | Literal["x"]
# Rest fields: insert before note column, duration denominator, source bounds.
Rest = tuple[int, int, Box]


@dataclass(slots=True)
class DetectedNote:
    string: int
    fret: Fret | None
    box: Box
    confident: bool
    implicit_tie: bool = False


@dataclass(slots=True)
class Measure:
    columns: list[list[DetectedNote]]
    box: Box
    durations: tuple[int | None, ...] | None = None
    rests: tuple[Rest, ...] = ()
    engraved: bool = False
    rhythm_marks: "RhythmMarks | None" = None


@dataclass(slots=True)
class Recognition:
    measures: list[Measure]
    warnings: list[str]


@dataclass(frozen=True, slots=True)
class _Line:
    top: int
    bottom: int
    left: int
    right: int

    @property
    def center(self) -> float:
        return (self.top + self.bottom - 1) / 2


@dataclass(frozen=True, slots=True)
class _System:
    lines: list[_Line]
    spacing: float
    left: int
    right: int
    bars: list[tuple[int, int]]


def _tab_grayscale(image: Image.Image) -> np.ndarray:
    """Return dark ink on a light background without changing pixel coordinates."""
    if "A" in image.getbands() or "transparency" in image.info:
        rgba = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
    gray = np.asarray(image.convert("L"))
    if np.median(gray) >= 128:
        return gray

    # Bright neutral strokes are visible in every channel. Using the darkest
    # channel attenuates saturated playback cursors before inverting the image.
    return 255 - np.asarray(image.convert("RGB")).min(axis=2)


def _flatten_background(gray: np.ndarray) -> np.ndarray:
    radius = max(2, round(min(gray.shape) / 30))
    blurred = Image.fromarray(gray).filter(ImageFilter.GaussianBlur(radius))
    contrast = np.asarray(blurred, dtype=np.int16) - gray
    # Restore weak strokes while moving the slowly varying background to white.
    return 255 - np.clip((9 * contrast + 4) // 8, 0, 255).astype(np.uint8)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return the half-open bounds of each consecutive run of true pixels."""
    edges = np.flatnonzero(np.diff(np.pad(mask, 1)))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _join_runs(runs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    joined: list[tuple[int, int]] = []
    for left, right in runs:
        if joined and left - joined[-1][1] <= gap:
            joined[-1] = joined[-1][0], right
        else:
            joined.append((left, right))
    return joined


def _horizontal_lines(ink: np.ndarray) -> list[_Line]:
    width = ink.shape[1]
    length = max(7, min(20, width // 75))
    windows = width - length + 1
    straight = ink[:, :windows].copy()
    for shift in range(1, length):
        straight &= ink[:, shift : shift + windows]
    support = np.count_nonzero(straight, axis=1)
    minimum_support = max(9, round(width * 0.10), round(int(support.max()) * 0.16))
    lines = []
    for top, bottom in _runs(support >= minimum_support):
        xs = np.flatnonzero(straight[top:bottom].any(axis=0))
        lines.append(_Line(top, bottom, int(xs[0]), int(xs[-1]) + length))
    return lines


def _vertical_bars(
    ink: np.ndarray, lines: list[_Line], left: int, right: int, spacing: float
) -> list[tuple[int, int]]:
    vertical = ink[lines[0].top : lines[-1].bottom, left:right]
    spans_staff = vertical.mean(axis=0) >= 0.79
    for upper, lower in zip(lines, lines[1:]):
        middle = round((upper.center + lower.center) / 2)
        spans_staff &= ink[middle, left:right]
    narrow = [(a, b) for a, b in _runs(spans_staff) if b - a <= max(4, spacing * 0.55)]
    top, bottom = lines[0].top, lines[-1].bottom
    bars = []
    for a, b in _join_runs(narrow, max(1, round(spacing * 0.43))):
        start, end = left + a, left + b
        at_edge = min(start - left, right - end) <= spacing * 0.45
        if at_edge or not (_stem_extension(ink[bottom:, start:end], spacing)
                           or _stem_extension(ink[:top, start:end][::-1], spacing)):
            bars.append((start, end))
    return bars


def _stem_extension(ink: np.ndarray, spacing: float) -> bool:
    # A rhythmic stem continues beyond the outer string and stops at a beam.
    # A long, uninterrupted line can instead connect two staves.
    limit = round(3 * spacing)
    outside = ink[:limit].any(axis=1)
    return any(start <= 1 and end - start >= spacing * 0.55 and end < len(outside)
               for start, end in _runs(outside))


def _find_systems(ink: np.ndarray) -> tuple[list[_System], list[_Line]]:
    lines = _horizontal_lines(ink)
    candidates = []
    for index in range(len(lines) - 5):
        group = lines[index : index + 6]
        steps = np.diff([line.center for line in group])
        spacing = float(steps.mean())
        deviation = float(np.max(np.abs(steps - spacing)))
        if spacing < 4 or deviation > max(1.0, spacing * 0.16):
            continue
        if any(line.bottom - line.top > spacing * 0.46 for line in group):
            continue
        left = round(float(np.median([line.left for line in group])))
        right = round(float(np.median([line.right for line in group])))
        common_width = min(line.right for line in group) - max(line.left for line in group)
        if common_width < max(21, spacing * 2.2, (right - left) * 0.68):
            continue
        bars = _vertical_bars(ink, group, left, right, spacing)
        score = (min(2, len(bars)), -deviation / spacing, common_width)
        candidates.append((score, index, _System(group, spacing, left, right, bars)))

    selected: list[_System] = []
    used: set[int] = set()
    for _, index, system in sorted(candidates, key=lambda candidate: candidate[0], reverse=True):
        indices = range(index, index + 6)
        if used.isdisjoint(indices):
            selected.append(system)
            used.update(indices)
    selected.sort(key=lambda system: (system.lines[0].top, system.left))
    return selected, [line for index, line in enumerate(lines) if index not in used]


def _bands(system: _System, height: int) -> list[int]:
    centers = [line.center for line in system.lines]
    radius = system.spacing / 2
    edges = [max(0, round(centers[0] - radius))]
    edges.extend(round((above + below) / 2) for above, below in zip(centers, centers[1:]))
    edges.append(min(height, round(centers[-1] + radius + 1)))
    return edges


def _shape(mask: np.ndarray, darkness: np.ndarray) -> tuple[np.ndarray, float]:
    ys, xs = np.nonzero(mask)
    trimmed = darkness[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    tile = Image.fromarray(trimmed)
    pixels = np.asarray(tile.resize((24, 24), Image.Resampling.BILINEAR), dtype=np.float32)
    return pixels.ravel() / 255, log(trimmed.shape[1] / trimmed.shape[0])


_MUTED_FRET = 25
_OUTSIDE_FRET_RANGE = 26
_FONT_FILES = (
    "arial.ttf", "arialbd.ttf", "segoeui.ttf", "segoeuib.ttf", "calibri.ttf",
    "calibrib.ttf", "tahoma.ttf", "verdana.ttf", "verdanab.ttf", "consola.ttf",
)


@lru_cache(maxsize=1)
def _templates() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fonts_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
    # Other digit pairs and common TAB symbols compete with valid frets so that
    # unfamiliar markings are less likely to turn into plausible fret numbers.
    tokens = [(str(value), min(value, _OUTSIDE_FRET_RANGE)) for value in range(100)]
    tokens[_MUTED_FRET] = (str(_MUTED_FRET), _OUTSIDE_FRET_RANGE)
    tokens.extend((f"0{digit}", _OUTSIDE_FRET_RANGE) for digit in range(10))
    tokens.extend((mark, _OUTSIDE_FRET_RANGE) for mark in "?hHpPbBrR/\\+~sTIl")
    tokens.extend((mark, _MUTED_FRET) for mark in "xX")
    shapes, ratios, labels = [], [], []
    for size in (11, 14, 18, 22, 25, 32):
        fonts = [ImageFont.load_default(size=size)]
        for name in _FONT_FILES:
            try:
                fonts.append(ImageFont.truetype(str(fonts_dir / name), size))
            except OSError:
                continue
        for font in fonts:
            for token, label in tokens:
                left, top, right, bottom = font.getbbox(token)
                image = Image.new("L", (right - left, bottom - top))
                ImageDraw.Draw(image).text((-left, -top), token, fill=255, font=font)
                raster = np.asarray(image)
                mask = raster >= 52
                shape, ratio = _shape(mask, raster * mask)
                shapes.append(shape)
                ratios.append(ratio)
                labels.append(label)
    return np.stack(shapes), np.array(ratios, dtype=np.float32), np.array(labels)


def _read_fret(glyph: np.ndarray, darkness: np.ndarray) -> Fret | None:
    normalized = (darkness.astype(np.float32) * (255 / darkness.max())).astype(np.uint8)
    shape, ratio = _shape(glyph, normalized * glyph)
    templates, ratios, labels = _templates()
    scores = np.abs(templates - shape).mean(axis=1) + 0.14 * np.abs(ratios - ratio)
    by_fret = np.full(_OUTSIDE_FRET_RANGE + 1, np.inf, dtype=np.float32)
    np.minimum.at(by_fret, labels, scores)
    best, second = np.argsort(by_fret)[:2]
    if best == _OUTSIDE_FRET_RANGE or by_fret[best] > 0.18 or by_fret[second] - by_fret[best] < 0.020:
        return None
    return "x" if best == _MUTED_FRET else int(best)


# A run stores one row and a half-open horizontal range.
_Run = tuple[int, int, int]


def _connected_marks(ink: np.ndarray) -> list[list[_Run]]:
    """Find eight-connected ink using horizontal runs instead of individual pixels."""
    runs: list[_Run] = []
    parents: list[int] = []

    def root(index: int) -> int:
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    previous_start = previous_end = 0
    for y, row in enumerate(ink):
        start = len(runs)
        neighbor = previous_start
        for left, right in _runs(row):
            index = len(runs)
            runs.append((y, left, right))
            parents.append(index)
            while neighbor < previous_end and runs[neighbor][2] < left:
                neighbor += 1
            for other in range(neighbor, previous_end):
                if runs[other][1] > right:
                    break
                parents[root(index)] = root(other)
        previous_start, previous_end = start, len(runs)

    marks: dict[int, list[_Run]] = {}
    for index, run in enumerate(runs):
        marks.setdefault(root(index), []).append(run)
    return list(marks.values())


def _mark_box(mark: list[_Run]) -> Box:
    return min(left for _, left, _ in mark), mark[0][0], max(right for _, _, right in mark), mark[-1][0] + 1


def _slur(ink: np.ndarray, spacing: float) -> bool:
    height, width = ink.shape
    if width < spacing * 1.15 or width < height * 1.6 or ink.mean() > 0.37:
        return False
    tip_width = max(1, width // 5)
    left_tip = np.nonzero(ink[:, :tip_width])[0].mean()
    right_tip = np.nonzero(ink[:, -tip_width:])[0].mean()
    middle = np.nonzero(ink[:, width // 3 : width * 2 // 3])[0].mean()
    return abs(left_tip - right_tip) <= spacing * 0.25 and abs((left_tip + right_tip) / 2 - middle) >= spacing * 0.18


def _whole_bar_rest(ink: np.ndarray, top: int, centers: list[float], spacing: float) -> bool:
    height, width = ink.shape
    if not (spacing * 0.20 <= height <= spacing * 0.52 and spacing * 0.55 <= width <= spacing * 1.25):
        return False
    if width < height * 1.5 or ink.mean() < 0.72:
        return False
    return any(min(abs(top - center), abs(top + height - 1 - center)) <= max(2, spacing * 0.13)
               for center in centers[1:-1])


def _stem(box: Box, edges: list[int], spacing: float) -> bool:
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    if width > max(3, spacing * 0.32) or height < max(6, spacing * 0.53, 2.65 * width):
        return False
    return height >= 0.94 * spacing or any(
        min(abs(top - edge), abs(bottom - edge)) <= max(2, 0.12 * spacing) for edge in edges
    )


def _centered_fret_one(
    pixels: np.ndarray, mark: list[_Run], box: Box, centers: list[float], spacing: float, background: int,
) -> bool:
    left, top, right, bottom = box
    center = (top + bottom - 1) / 2
    if bottom - top > spacing * 1.10 or all(abs(center - y) > max(1, spacing * 0.16) for y in centers):
        return False

    # A narrow printed 1 can reach the same string-band edges as a short stem.
    # Compare its isolated shape before removing it from a possible two-digit fret.
    glyph = np.zeros((bottom - top, right - left), dtype=bool)
    for row, start, end in mark:
        glyph[row - top, start - left : end - left] = True
    darkness = np.maximum(0, background - pixels[top:bottom, left:right].astype(np.int16)) * glyph
    return _read_fret(glyph, darkness) == 1


def _stem_fragment(box: Box, stems: set[Box], edges: list[int], spacing: float) -> bool:
    left, top, right, bottom = box
    if right - left > max(3, spacing * 0.25) or bottom - top > spacing * 0.44:
        return False
    if all(abs((top + bottom) / 2 - edge) > max(2, spacing * 0.13) for edge in edges):
        return False
    return any(abs((left + right) - (a + b)) <= max(4, spacing * 0.20) for a, _, b, _ in stems)


def _staff_marks(pixels: np.ndarray, system: _System, bands: list[int], background: int) -> np.ndarray:
    spacing = system.spacing
    y0 = bands[0]
    glyph_ink = pixels <= min(208, background - 27)
    ink = glyph_ink.copy()
    # On a staff row, keep darker glyph ink and strokes that cross the line.
    # Remove long horizontal runs even when staff and notes have the same color.
    for line in system.lines:
        top, bottom = line.top - y0, line.bottom - y0
        crosses = ink[max(0, top - 2) : top].any(axis=0) & ink[bottom : bottom + 2].any(axis=0)
        for y in range(top, bottom):
            for left, right in _runs(ink[y]):
                if right - left >= max(9, spacing * 0.80):
                    segment = pixels[y, left:right]
                    staff_gray = int(np.median(segment))
                    ink[y, left:right] &= crosses[left:right] | (segment < max(0, staff_gray - 18))
    for left, right in system.bars:
        ink[:, left - system.left : right - system.left] = False

    marks = [(mark, _mark_box(mark)) for mark in _connected_marks(ink)]
    first_bar = system.bars[0][1] - system.left
    centers = [line.center - y0 for line in system.lines]
    edges = [edge - y0 for edge in bands]
    opening_symbols = [box for _, box in marks if 0 <= box[0] - first_bar <= 5 * spacing
                       and box[3] - box[1] > 1.05 * spacing and 0.58 * spacing <= box[2] - box[0] <= 2.2 * spacing]
    stems = {box for mark, box in marks if _stem(box, edges, spacing)
             and not _centered_fret_one(pixels, mark, box, centers, spacing, background)}
    for mark, box in marks:
        left, top, right, bottom = box
        width, height = right - left, bottom - top
        # A TAB clef or a stacked meter occupies multiple string bands at the opening.
        opening_symbol = box in opening_symbols and (
            height > 1.8 * spacing or any(other != box and min(right, other[2]) - max(left, other[0]) > width / 2
                                         for other in opening_symbols)
        )
        shape = ink[top:bottom, left:right]
        if (opening_symbol or box in stems or _stem_fragment(box, stems, edges, spacing)
                or _slur(shape, spacing) or _whole_bar_rest(shape, top, centers, spacing)):
            for y, start, end in mark:
                glyph_ink[y, start:end] = False
    return glyph_ink


def _clean_staff_crossing(
    band: np.ndarray, pixels: np.ndarray, start: int, end: int, line_start: int, line_end: int
) -> np.ndarray:
    glyph = band[:, start:end].copy()
    above = glyph[max(0, line_start - 2) : line_start].any(axis=0)
    below = glyph[line_end : line_end + 2].any(axis=0)
    for y in range(line_start, line_end):
        row = glyph[y]
        crossing = np.zeros_like(row)
        line_gray = 255
        if start > 0 and band[y, start - 1]:
            crossing |= np.logical_and.accumulate(row)
            line_gray = int(pixels[y, start - 1])
        if end < band.shape[1] and band[y, end]:
            crossing |= np.logical_and.accumulate(row[::-1])[::-1]
            line_gray = min(line_gray, int(pixels[y, end]))
        darker = pixels[y, start:end] < max(0, line_gray - 18)
        row &= ~crossing | darker | (above & below)
    return glyph


def _read_split_fret(glyph: np.ndarray, darkness: np.ndarray, spacing: float) -> int | None:
    parts = _runs(glyph.any(axis=0))
    if len(parts) != 2:
        return None
    slices = [slice(left, right) for left, right in parts]
    rows = [np.flatnonzero(glyph[:, part].any(axis=1)) for part in slices]
    tolerance = max(1, round(spacing * 0.10))
    if max(abs(rows[0][0] - rows[1][0]), abs(rows[0][-1] - rows[1][-1])) > tolerance:
        return None
    first, second = (_read_fret(glyph[:, part], darkness[:, part]) for part in slices)
    if first in (1, 2) and isinstance(second, int) and 0 <= second <= 9:
        value = first * 10 + second
        if value <= 24:
            return value
    return None


def _notes_on_string(
    pixels: np.ndarray, band: np.ndarray, line: _Line, string: int, box: Box, spacing: float, background: int
) -> Iterator[DetectedNote]:
    x0, y0, _, _ = box
    line_start, line_end = line.top - y0, line.bottom - y0
    without_line = band[:line_start].any(axis=0) | band[line_end:].any(axis=0)
    for left, right in _join_runs(_runs(without_line), max(1, round(spacing * 0.30))):
        glyph = _clean_staff_crossing(band, pixels, left, right, line_start, line_end)
        ys, xs = np.nonzero(glyph)
        top, bottom = int(ys.min()), int(ys.max()) + 1
        if bottom - top < max(3, spacing * 0.30):
            continue
        if abs(y0 + (top + bottom - 1) / 2 - line.center) > max(2, spacing * 0.30):
            continue
        darkness = np.maximum(0, background - pixels[:, left:right].astype(np.int16)) * glyph
        fret = None
        if right - left <= spacing * 2.1:
            fret = _read_fret(glyph, darkness)
            if fret is None:
                fret = _read_split_fret(glyph, darkness, spacing)
        note_box = x0 + left + int(xs.min()), y0 + top, x0 + left + int(xs.max()) + 1, y0 + bottom
        yield DetectedNote(string, fret, note_box, fret is not None)


def _group_columns(notes: list[DetectedNote], spacing: float) -> list[list[DetectedNote]]:
    def center(note: DetectedNote) -> float:
        return (note.box[0] + note.box[2]) / 2

    columns: list[list[DetectedNote]] = []
    tolerance = max(2, spacing * 0.28)
    for note in sorted(notes, key=center):
        if (
            columns
            and center(note) - center(columns[-1][0]) <= tolerance
            and all(note.string != other.string for other in columns[-1])
        ):
            columns[-1].append(note)
        else:
            columns.append([note])
    for column in columns:
        column.sort(key=lambda note: note.string)
    return columns


@dataclass(frozen=True, slots=True)
class _BeamedStem:
    x: int
    bands: list[tuple[int, int]]
    primary: float | None


def _beamed_stem(
    ink: np.ndarray, left: int, right: int, center: float, start_limit: int, spacing: float
) -> _BeamedStem | None:
    # Look for the vertical stroke near this note column, measuring away from the staff.
    minimum_stem = max(4, round(0.56 * spacing))
    candidates = []
    for x in range(left, right):
        for start, end in _join_runs(_runs(ink[:, x]), 1):
            if start <= start_limit and end - start >= minimum_stem:
                candidates.append((end - start, -abs(x - center), x, start, end))
    if not candidates:
        return None
    _, _, x, start, end = max(candidates)

    # Just beyond either side of the thin stem, a beam or a beamlet extends horizontally.
    # A beamlet need not reach the next note, and it can point in either direction.
    reach = max(3, round(0.33 * spacing))
    near_end = max(start, end - round(1.6 * spacing))
    rows = ink[near_end:end]
    across = np.zeros(len(rows), dtype=bool)
    for ray in (rows[:, max(0, x - reach):x + 1], rows[:, x:x + reach + 1]):
        if ray.shape[1] == reach + 1:
            across |= ray.mean(axis=1) >= 0.90
    bands = [(near_end + a, near_end + b) for a, b in _runs(across)]
    primary = None
    if bands and end < len(ink) and end - bands[-1][1] <= max(2, round(0.23 * spacing)):
        first, last = bands[-1]
        primary = (first + last - 1) / 2
    return _BeamedStem(x, bands, primary)


def _beam_connects(ink: np.ndarray, a: _BeamedStem, b: _BeamedStem, spacing: float) -> bool:
    if a.primary is None or b.primary is None or a.x >= b.x:
        return False
    width = b.x - a.x
    if abs(a.primary - b.primary) > max(0.5 * spacing, 0.27 * width):
        return False
    xs = np.arange(a.x, b.x + 1)
    path = np.rint(np.linspace(a.primary, b.primary, len(xs))).astype(int)
    tolerance = max(1, round(0.09 * spacing))
    offsets = np.arange(-tolerance, tolerance + 1)[:, None]
    rows = np.clip(path + offsets, 0, len(ink) - 1)
    return bool(ink[rows, xs].any(axis=0).mean() >= 0.93)


def _beamed_duration(stem: _BeamedStem, spacing: float) -> int | None:
    centers = [(a + b - 1) / 2 for a, b in reversed(stem.bands)]
    if not 1 <= len(centers) <= 3:
        return None
    # The inner bands should follow the primary with plausible, distinct spacing.
    if any(not 0.17 * spacing <= a - b <= 0.85 * spacing for a, b in zip(centers, centers[1:])):
        return None
    return (8, 16, 32)[len(centers) - 1]


def _beam_side(
    ink: np.ndarray,
    columns: list[list[DetectedNote]],
    x0: int,
    staff_edge: int,
    spacing: float,
    *,
    down: bool,
) -> tuple[int | None, ...] | None:
    centers = [float(np.median([(note.box[0] + note.box[2] - 1) / 2 for note in column])) - x0
               for column in columns]
    width = ink.shape[1]
    padding = max(2, round(0.20 * spacing))
    stems = []
    for i, (column, center) in enumerate(zip(columns, centers)):
        note = column[-1] if down else column[0]
        left, top, right, bottom = note.box
        left = max(0, left - x0 - padding, round((centers[i - 1] + center) / 2) if i else 0)
        right = min(width, right - x0 + padding,
                    round((center + centers[i + 1]) / 2) if i + 1 < len(centers) else width)
        protrusion = max(0, bottom - staff_edge if down else staff_edge - top)
        start_limit = protrusion + max(2, round(spacing * (1.10 if down and note.implicit_tie else 0.27)))
        stems.append(_beamed_stem(ink, left, right, center, start_limit, spacing))

    if not any(stem is not None and stem.bands for stem in stems):
        return None
    durations: list[int | None] = [None] * len(columns)
    visible = [(i, stem) for i, stem in enumerate(stems) if stem is not None]
    for (i, a), (j, b) in zip(visible, visible[1:]):
        if _beam_connects(ink, a, b, spacing):
            durations[i] = _beamed_duration(a, spacing)
            durations[j] = _beamed_duration(b, spacing)
    return tuple(durations)


def _read_beam_durations(
    gray: np.ndarray, system: _System, measures: list[Measure], background: int,
    top_limit: int, bottom_limit: int,
) -> None:
    top, bottom = system.lines[0].top, system.lines[-1].bottom
    reach = round(3 * system.spacing)
    ink_threshold = min(173, background - 45)
    for measure in measures:
        if not measure.columns:
            continue
        left, _, right, _ = measure.box
        above = gray[max(top_limit, top - reach):top, left:right][::-1] <= ink_threshold
        below = gray[bottom:min(bottom_limit, bottom + reach), left:right] <= ink_threshold
        up = _beam_side(above, measure.columns, left, top, system.spacing, down=False)
        down = _beam_side(below, measure.columns, left, bottom, system.spacing, down=True)
        if up is not None and down is not None:
            measure.durations = tuple(b if a is None else a if b is None or a == b else None
                                      for a, b in zip(up, down))
        else:
            measure.durations = up if down is None else down

    if any(measure.durations is not None for measure in measures):
        for measure in measures:
            if measure.columns and measure.durations is None:
                measure.durations = (None,) * len(measure.columns)


def _is_partial_system(lines: list[_Line]) -> bool:
    for first, second, third in zip(lines, lines[1:], lines[2:]):
        spacing = second.center - first.center
        common_width = min(first.right, second.right, third.right) - max(first.left, second.left, third.left)
        if spacing >= 4 and abs(third.center - second.center - spacing) <= max(1, spacing * 0.16):
            if common_width >= spacing * 3:
                return True
    return False


def _left_connector(ink: np.ndarray, upper: _System, lower: _System) -> bool:
    spacing = min(upper.spacing, lower.spacing)
    if abs(upper.left - lower.left) > max(2, spacing * 0.30):
        return False
    top, bottom = upper.lines[-1].bottom, lower.lines[0].top
    if bottom - top < spacing * 0.7:
        return False
    reach = round(spacing * 0.75)
    left = max(0, min(upper.left, lower.left) - reach)
    right = max(upper.left, lower.left) + reach + 1
    return bool(ink[top:bottom, left:right].mean(axis=0).max() >= 0.92)


def _staff_groups(ink: np.ndarray, systems: list[_System]) -> list[list[_System]]:
    groups: list[list[_System]] = []
    for system in systems:
        if groups and _left_connector(ink, groups[-1][-1], system):
            groups[-1].append(system)
        else:
            groups.append([system])
    return groups


def _read_staff(gray: np.ndarray, system: _System, background: int) -> list[Measure]:
    if len(system.bars) < 2:
        return []
    bands = _bands(system, gray.shape[0])
    staff = gray[bands[0] : bands[-1], system.left : system.right]
    marks = _staff_marks(staff, system, bands, background)
    measures = []
    for left, right in zip(system.bars, system.bars[1:]):
        if right[0] - left[1] < system.spacing:
            continue
        x = slice(left[1] - system.left, right[0] - system.left)
        notes = []
        for index, line in enumerate(system.lines):
            y = slice(bands[index] - bands[0], bands[index + 1] - bands[0])
            box = (left[1], bands[index], right[0], bands[index + 1])
            notes.extend(_notes_on_string(staff[y, x], marks[y, x], line, index + 1, box, system.spacing, background))
        measures.append(Measure(_group_columns(notes, system.spacing), (left[0], bands[0], right[1], bands[-1])))
    return measures


def _uses_open_edge(bar: Measure, system: _System) -> bool:
    return bar.box[0] < system.bars[0][0] or bar.box[2] > system.bars[-1][1]


def _read_engraved_variant(
    gray: np.ndarray, system: _System, background: int, baseline: list[Measure], top_limit: int, bottom_limit: int,
    *, staff_gray: np.ndarray, staff_background: int, detect_slides: bool,
) -> list[Measure]:
    if not system.bars:
        return []
    open_edges = (system.left <= 1 and system.bars[0][0] - system.left >= system.spacing,
                  system.right >= gray.shape[1] - 1 and system.right - system.bars[-1][1] >= system.spacing)
    if not any(open_edges) and (not baseline or all(
        bar.durations is not None and None not in bar.durations
        and all(note.confident for column in bar.columns for note in column)
        for bar in baseline
    )):
        return []
    from engraved_rhythm import add_implicit_ties, read_engraved_rhythm
    from engraving import read_engraved_staff
    from rhythm_marks import measure_length

    def quality(bar: Measure) -> tuple[bool, int, int, int]:
        notes = [note for column in bar.columns for note in column]
        unknown = sum(not note.confident for note in notes)
        durations = bar.durations or (None,) * len(bar.columns)
        missing = durations.count(None)
        complete = bool(notes) and unknown == 0 and measure_length(bar) is not None
        return complete, len(notes) - unknown, -unknown, -missing

    def candidates(pixels: np.ndarray, level: int) -> list[Measure]:
        return read_engraved_staff(pixels, system, level, open_edges=open_edges)

    selected = {bar.box: bar for bar in baseline}
    staff_candidates = candidates(staff_gray, staff_background)
    for bar in staff_candidates:
        selected.setdefault(bar.box, bar)

    def rank(bar: Measure, reference_length) -> tuple[bool, bool, int, int, int]:
        score = quality(bar)
        return score[0] and reference_length is not None and measure_length(bar) == reference_length, *score

    def check_bars(bars: list[Measure], timing_gray: np.ndarray, timing_background: int, reference_length=None) -> None:
        for bar in bars:
            previous = selected.get(bar.box)
            if not bar.columns:
                continue
            if previous is not None and previous.engraved and quality(previous)[0]:
                if reference_length is None or measure_length(previous) == reference_length:
                    continue
            add_implicit_ties(gray, system, bar, background, top_limit=top_limit, bottom_limit=bottom_limit)
            bar.durations, bar.rests, bar.rhythm_marks = read_engraved_rhythm(
                gray, system, bar, background, top_limit=top_limit, bottom_limit=bottom_limit,
            )
            if timing_gray is not gray and (bar.durations is None or None in bar.durations):
                alternate = read_engraved_rhythm(
                    timing_gray, system, bar, timing_background, top_limit=top_limit, bottom_limit=bottom_limit,
                )
                measured = sum(value is not None for value in bar.durations or ())
                if sum(value is not None for value in alternate[0] or ()) > measured:
                    bar.durations, bar.rests, bar.rhythm_marks = alternate
            if bar.durations is None and not bar.rests:
                if detect_slides and previous is not None and previous.durations is None and not previous.rests:
                    from engraved_effects import recovers_slide_frets

                    if recovers_slide_frets(gray, previous, bar, system.spacing):
                        selected[bar.box] = bar
                continue
            bar.engraved = True
            if previous is None or previous is bar or rank(bar, reference_length) >= rank(previous, reference_length):
                selected[bar.box] = bar

    check_bars(staff_candidates, staff_gray, staff_background)
    complete = [bar for bar in selected.values() if not _uses_open_edge(bar, system)]
    lengths = Counter(measure_length(bar) for bar in complete if bar.engraved and quality(bar)[0])
    reference_length = None
    if lengths:
        length, count = lengths.most_common(1)[0]
        if count >= 2 and count > sum(lengths.values()) / 2:
            reference_length = length
    if any(not quality(bar)[0] or (reference_length is not None and measure_length(bar) != reference_length)
           for bar in complete):
        alternate = gray if staff_gray is not gray else _flatten_background(gray)
        alternate_background = int(np.percentile(alternate, 90))
        check_bars(candidates(alternate, alternate_background),
                   alternate if staff_gray is gray else staff_gray,
                   alternate_background if staff_gray is gray else staff_background, reference_length)

    # A cropped bar can have legible notes and still be missing beats.
    if reference_length is None:
        lengths = {measure_length(bar) for bar in selected.values()
                   if not _uses_open_edge(bar, system) and bar.engraved and quality(bar)[0]}
        reference_length = lengths.pop() if len(lengths) == 1 else None
    for box, bar in list(selected.items()):
        if _uses_open_edge(bar, system) and (not quality(bar)[0] or (
            reference_length is not None and measure_length(bar) != reference_length
        )):
            del selected[box]
    return sorted(selected.values(), key=lambda bar: bar.box[0])


def _bars_align(first: _System, second: _System) -> bool:
    tolerance = max(2, min(first.spacing, second.spacing) * 0.30)
    return len(first.bars) == len(second.bars) and all(
        abs((a + b) / 2 - (c + d) / 2) <= tolerance
        for (a, b), (c, d) in zip(first.bars, second.bars)
    )


_PARALLEL_ERROR = "截图包含无法确定的并行 TAB，请框选其中一条轨道再识别。"


def recognize(image: Image.Image, *, detect_slides: bool = False) -> Recognition:
    """Read measures in staff order, optionally rereading fret glyphs joined by slides."""
    if not isinstance(image, Image.Image) or image.width < 36 or image.height < 24:
        raise ValueError("截图太小，请框选完整的六线谱。")
    gray = _tab_grayscale(image)
    background = int(np.percentile(gray, 90))
    line_ink = gray <= min(238, background - 14)
    systems, extra_lines = _find_systems(line_ink)
    staff_gray, staff_background = gray, background
    if not any(system.bars for system in systems):
        adjusted = _flatten_background(gray)
        adjusted_background = int(np.percentile(adjusted, 90))
        adjusted_ink = adjusted <= min(238, adjusted_background - 14)
        adjusted_systems, adjusted_extra = _find_systems(adjusted_ink)
        if any(system.bars for system in adjusted_systems):
            staff_gray, staff_background = adjusted, adjusted_background
            systems, extra_lines, line_ink = adjusted_systems, adjusted_extra, adjusted_ink
    if not systems:
        raise ValueError("未找到六根等距弦线，请截取完整的六线谱。")
    from rhythm_marks import read_rhythm_marks

    measures: list[Measure] = []
    clipped_bar = False
    clipped_staff = _is_partial_system(extra_lines)
    parallel_track = None
    inferred_edges = False
    for group in _staff_groups(line_ink, systems):
        staff_measures = [_read_staff(staff_gray, staff, staff_background) for staff in group]
        if len(group) == 1:
            index = 0
        else:
            if any(not bars or not _bars_align(group[0], staff) for staff, bars in zip(group, staff_measures)):
                raise ValueError(_PARALLEL_ERROR)
            active = [index for index, bars in enumerate(staff_measures) if any(bar.columns for bar in bars)]
            if len(active) != 1 or parallel_track not in (None, active[0] + 1):
                raise ValueError(_PARALLEL_ERROR)
            index = active[0]
            if not any(note.confident for bar in staff_measures[index] for column in bar.columns for note in column):
                raise ValueError(_PARALLEL_ERROR)
            parallel_track = index + 1

        system = group[index]
        bars = staff_measures[index]
        spacing = system.spacing
        staff_index = systems.index(system)
        margin = round(spacing * 0.65)
        top_limit = systems[staff_index - 1].lines[-1].bottom + margin if staff_index else 0
        bottom_limit = (systems[staff_index + 1].lines[0].top - margin
                        if staff_index + 1 < len(systems) else gray.shape[0])
        if bars:
            _read_beam_durations(gray, system, bars, background, top_limit, bottom_limit)
        alternative = (_read_engraved_variant(
            gray, system, background, bars, top_limit, bottom_limit,
            staff_gray=staff_gray, staff_background=staff_background, detect_slides=detect_slides,
        ) if len(group) == 1 else [])
        open_edges = any(_uses_open_edge(bar, system) for bar in alternative)
        if alternative:
            inferred_edges |= open_edges
            bars = alternative
        if not bars:
            clipped_bar = True
            continue
        left_margin = system.bars[0][0] - system.left
        right_margin = system.right - system.bars[-1][1]
        if not open_edges:
            clipped_bar |= (
                max(left_margin, right_margin) > max(3, spacing * 0.55)
                or (system.left <= 1 and left_margin > 1)
                or (system.right >= image.width - 1 and right_margin > 1)
            )
        clipped_staff |= (
            system.lines[0].center < spacing * 0.38
            or image.height - 1 - system.lines[-1].center < spacing * 0.38
        )
        for bar in bars:
            marks = bar.rhythm_marks or read_rhythm_marks(
                gray, system, bar, bar.rests, background, top_limit=top_limit, bottom_limit=bottom_limit,
            )
            if marks.dotted_notes or marks.dotted_rests or marks.triplets or marks.uncertain:
                bar.rhythm_marks = marks
                if bar.durations is None:
                    bar.durations = (None,) * len(bar.columns)
            else:
                bar.rhythm_marks = None
        measures.extend(bars)

    if not measures:
        raise ValueError("未找到完整小节，请把小节两侧的竖线一起截入。")

    warnings = []
    if inferred_edges:
        warnings.append("外侧小节线未截入，已按截图边缘预览。请核对首尾小节后追加。")
    if clipped_bar:
        warnings.append("有小节边界未完整截入，仅识别两侧竖线都可见的小节。")
    if clipped_staff:
        warnings.append("部分弦线或边缘品位可能被裁切，请对照截图。")
    uncertain = sum(not note.confident for measure in measures for column in measure.columns for note in column)
    if uncertain:
        warnings.append(f"有 {uncertain} 处品位无法确认，请对照截图。")
    implied = sum(note.implicit_tie for measure in measures for column in measure.columns for note in column)
    if implied:
        warnings.append(f"有 {implied} 处延音未标数字，已沿用前音品位，请核对。")
    empty = sum(not measure.columns for measure in measures)
    if empty:
        warnings.append(f"有 {empty} 小节未检测到品位。")
    if any(measure.durations is not None and None in measure.durations for measure in measures):
        warnings.append("部分节奏无法确认，请核对时值。")
    if any(bar.rhythm_marks is not None and bar.rhythm_marks.uncertain for bar in measures):
        warnings.append("部分附点或三连音范围无法确认，请核对时值。")
    if parallel_track is not None:
        warnings.append(f"检测到并行 TAB，本批预览第 {parallel_track} 轨，请确认后追加。")
    return Recognition(measures, warnings)
