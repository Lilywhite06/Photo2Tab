"""Generate the two screenshots used in the continuous-append demo."""

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

# Sample index → measures → note columns → (string, fret).
SAMPLE_NOTES = {
    1: (
        (((1, 0),), ((2, 5),), ((1, 12), (3, 9)), ((4, 7),)),
        (((4, 2), (5, 2), (6, 0)), ((3, 4),), ((2, 8),), ((1, 10),)),
        (((5, 3),), ((2, 5), (4, 5)), ((3, 7),), ((1, 14), (2, 15))),
        (((4, 9),), ((3, 11),), ((3, 12),), ((1, 7), (2, 8), (3, 9))),
    ),
    2: (
        (((1, 17),), ((2, 18),), ((1, 15), (3, 16)), ((5, 0),)),
        (((6, 3),), ((4, 5), (5, 5)), ((1, 21),), ((2, 24),)),
        (((3, 2),), ((1, 0), (2, 1), (3, 2)), ((4, 10),), ((1, 12),)),
    ),
}


def _font(name: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fonts_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Fonts"
    try:
        return ImageFont.truetype(str(fonts_dir / name), size)
    except OSError:
        return ImageFont.load_default(size=size)


def sample_image(index: int) -> Image.Image:
    """Return a fresh screenshot containing sample 1 (4 bars) or 2 (3 bars)."""
    if index not in SAMPLE_NOTES:
        raise ValueError("示例编号须为 1 或 2。")

    measures = SAMPLE_NOTES[index]
    left, top = 45, 36
    spacing, measure_width = (22, 190) if index == 1 else (25, 204)
    right = left + measure_width * len(measures)
    bottom = top + 5 * spacing
    background = "#ffffff" if index == 1 else "#fffefb"
    image = Image.new("RGB", (right + 24, bottom + 36), background)
    draw = ImageDraw.Draw(image)
    number_font = _font("arial.ttf" if index == 1 else "segoeuib.ttf", spacing)
    label_font = _font("arialbd.ttf", 15)

    for string in range(6):
        y = top + string * spacing
        draw.line((left, y, right, y), fill="#575962", width=1)
    for bar in range(len(measures) + 1):
        x = left + bar * measure_width
        draw.line((x, top, x, bottom), fill="#343740", width=2)
    for row, letter in enumerate("TAB", start=1):
        draw.text((25, top + row * spacing), letter, fill="#343740", font=label_font, anchor="mm")

    for bar, columns in enumerate(measures):
        for position, notes in enumerate(columns):
            x = left + bar * measure_width + (position + 0.5) * measure_width / len(columns)
            for string, fret in notes:
                y = top + (string - 1) * spacing
                text = str(fret)
                l, t, r, b = number_font.getbbox(text)
                origin = (round(x - (l + r) / 2), round(y - (t + b) / 2))
                ox, oy = origin
                draw.rectangle((ox + l - 2, oy + t - 1, ox + r + 2, oy + b + 1), fill=background)
                draw.text(origin, text, fill="#181922", font=number_font)

    return image
