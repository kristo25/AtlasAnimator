"""One-off script that generates icon.ico (the app icon) from scratch with
Pillow. Not part of the shipped app -- run once, commit the resulting
icon.ico, done. Kept here (rather than deleted after running) so the icon
can be regenerated or tweaked later without redesigning from nothing.

Design: a dark rounded square holding a 2x2 grid of sprite-frame cells in
different accent colors -- a visual shorthand for "atlas of frames". The
top-left cell gets a red outline, the same NORMAL_COLOR used in
atlas_view.py to highlight a detected frame, to tie the icon back to the
app's actual detection-preview UI.

The card has a light border around its edge -- without one, the original
version's near-black background (32,32,36) was close enough to Windows'
own dark Explorer/taskbar chrome that the icon read as four disconnected
colored squares floating with no visible logo boundary at small sizes,
rather than a single coherent icon. The border guarantees a visible edge
against both light and dark surrounding chrome.
"""
from __future__ import annotations

from PIL import Image, ImageDraw

SIZE = 256  # render large, downsample for smaller ico entries
BG = (32, 32, 36, 255)
BORDER = (225, 225, 230, 255)
BORDER_WIDTH = 10
CARD_RADIUS = 56
CELL_COLORS = [
    (90, 170, 235, 255),   # blue
    (235, 150, 60, 255),   # orange
    (120, 200, 140, 255),  # green
    (190, 120, 220, 255),  # purple
]
DETECT_RED = (255, 60, 60, 255)
GAP = 14
MARGIN = 34


def build_base() -> Image.Image:
    img = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Light border, then the dark card inset inside it -- guarantees a
    # crisp, visible icon edge no matter what's behind it.
    draw.rounded_rectangle(
        [(0, 0), (SIZE - 1, SIZE - 1)], radius=CARD_RADIUS, fill=BORDER
    )
    draw.rounded_rectangle(
        [(BORDER_WIDTH, BORDER_WIDTH), (SIZE - 1 - BORDER_WIDTH, SIZE - 1 - BORDER_WIDTH)],
        radius=CARD_RADIUS - BORDER_WIDTH,
        fill=BG,
    )

    inner = SIZE - 2 * MARGIN
    cell = (inner - GAP) // 2

    positions = [
        (MARGIN, MARGIN),
        (MARGIN + cell + GAP, MARGIN),
        (MARGIN, MARGIN + cell + GAP),
        (MARGIN + cell + GAP, MARGIN + cell + GAP),
    ]

    for (x, y), color in zip(positions, CELL_COLORS):
        draw.rounded_rectangle(
            [(x, y), (x + cell, y + cell)], radius=14, fill=color
        )

    # Detection-highlight outline on the top-left cell, echoing the red
    # frame-boxes drawn over a detected atlas in the real app.
    x, y = positions[0]
    outline_w = max(4, cell // 22)
    draw.rounded_rectangle(
        [(x - outline_w // 2, y - outline_w // 2), (x + cell + outline_w // 2, y + cell + outline_w // 2)],
        radius=16,
        outline=DETECT_RED,
        width=outline_w,
    )

    return img


def main() -> None:
    base = build_base()
    sizes = [256, 128, 64, 48, 32, 16]
    base.save(
        "icon.ico",
        sizes=[(s, s) for s in sizes],
    )
    base.save("icon_preview.png")
    print("Wrote icon.ico and icon_preview.png")


if __name__ == "__main__":
    main()
