"""The window and shortcut icon, drawn with Pillow (no image file to keep in sync).

    face3d\\Scripts\\python.exe -m src.ui.icon       # writes src/ui/icon.ico (used by make_shortcut.ps1)

A rounded teal square with a white head outline and two heatmap spots, one red (outward) and one blue
(inward): what the tool shows. Decoration only: no face, no data.
"""
from pathlib import Path

from PIL import Image, ImageDraw

TEAL, RED, BLUE = (15, 118, 110, 255), (200, 40, 40, 255), (33, 102, 172, 255)


def draw_icon(size=256):
    """The icon as an RGBA image of size x size pixels."""
    s = size / 256
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, size - 1, size - 1), radius=int(52 * s), fill=TEAL)
    d.ellipse((70 * s, 36 * s, 186 * s, 182 * s), outline="white", width=max(2, int(10 * s)))      # head
    d.rounded_rectangle((104 * s, 170 * s, 152 * s, 224 * s), radius=int(12 * s), fill="white")    # neck
    d.ellipse((84 * s, 108 * s, 116 * s, 140 * s), fill=RED)                                       # outward
    d.ellipse((142 * s, 108 * s, 174 * s, 140 * s), fill=BLUE)                                     # inward
    return img


if __name__ == "__main__":
    out = Path(__file__).with_name("icon.ico")
    draw_icon(256).save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("saved", out)
