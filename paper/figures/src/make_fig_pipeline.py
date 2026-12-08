"""Rebuild Figure 1 as a compact SVG deployment pipeline and rasterize it at 200 DPI."""
import html
import subprocess
import sys

from PIL import Image
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGDIR, OI

W, H = 900, 230


def esc(s):
    return html.escape(s, quote=True)


def text_block(x, y, lines, size=10, color="#26313B", weight="400", anchor="middle", leading=13):
    parts = [f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">']
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else leading
        parts.append(f'<tspan x="{x}" dy="{dy}">{esc(line)}</tspan>')
    parts.append("</text>")
    return "".join(parts)


def stage(x, y, w, h, fill, stroke, title, lines):
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>',
        text_block(x + w / 2, y + 24, [title], size=11.5, weight="700", color="#17202A"),
    ]
    if lines:
        out.append(text_block(x + w / 2, y + 43, lines, size=9.4, color="#43505C", leading=12))
    return "\n".join(out)


def arrow(x1, x2, y):
    return (
        f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="#59636F" stroke-width="2" '
        'stroke-linecap="round" marker-end="url(#arrow)"/>'
    )


def build_svg():
    accent = OI["vermillion"]
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="9.0in" height="2.3in" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, sans-serif">',
        '<defs>',
        '<marker id="arrow" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="7" markerHeight="7" orient="auto">',
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#59636F"/>',
        '</marker>',
        '</defs>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
    ]

    xs = [25, 195, 365, 535, 705]
    y, w, h = 45, 130, 78
    fills = ["#EAF2F9", "#FFF3E2", "#F3EAF7", "#FDEEEA", "#EAF6F1"]
    strokes = [OI["blue"], "#B98200", "#9C4F86", accent, OI["green"]]
    titles = ["Generate", "Perturb", "Upload", "JPEG recompression", "Detector verdict"]
    subtitles = [
        ["AI image"],
        ["imperceptible δ"],
        ["lossless PNG"],
        ["platform quality q80–q95"],
        ["real or fake"],
    ]
    for x, fill, stroke, title, lines in zip(xs, fills, strokes, titles, subtitles):
        parts.append(stage(x, y, w, h, fill, stroke, title, lines))
    for i in range(4):
        parts.append(arrow(xs[i] + w + 5, xs[i + 1] - 8, y + h / 2))

    # Deployment gates use the same accent hue and dashed leaders.
    x4 = xs[3] + w / 2
    x5 = xs[4] + w / 2
    parts += [
        f'<path d="M {x4} 124 L {x4} 151" fill="none" stroke="{accent}" stroke-width="1.6" stroke-dasharray="5 4" stroke-linecap="round"/>',
        text_block(x4, 171, ["Gate 1 · perturbation must survive compression"], size=9.5, weight="700", color=accent),
        f'<path d="M {x5} 124 L {x5} 194" fill="none" stroke="{accent}" stroke-width="1.6" stroke-dasharray="5 4" stroke-linecap="round"/>',
        text_block(x5, 216, ["Gate 2 · attacker must cover detector family"], size=9.5, weight="700", color=accent),
    ]
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    svg_path = FIGDIR / "fig_pipeline.svg"
    png_path = FIGDIR / "fig_pipeline.png"
    svg_path.write_text(build_svg(), encoding="utf-8")
    subprocess.run(
        ["rsvg-convert", "-d", "200", "-p", "200", str(svg_path), "-o", str(png_path)],
        check=True,
    )
    with Image.open(png_path) as im:
        im.save(png_path, dpi=(200, 200))
    print(png_path)


if __name__ == "__main__":
    main()
