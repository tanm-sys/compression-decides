"""Rebuild Figure 2 as an SVG loop diagram and rasterize it at 200 DPI."""
import html
import subprocess
import sys

from PIL import Image
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FIGDIR, OI

W, H = 720, 400


def esc(s):
    return html.escape(s, quote=True)


def text_block(x, y, lines, size=10.5, color="#26313B", weight="400", anchor="middle", leading=14):
    parts = [f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">']
    for i, line in enumerate(lines):
        dy = 0 if i == 0 else leading
        parts.append(f'<tspan x="{x}" dy="{dy}">{esc(line)}</tspan>')
    parts.append("</text>")
    return "".join(parts)


def node(x, y, w, h, fill, stroke, title, lines):
    out = [
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.7"/>',
        text_block(x + w / 2, y + 23, [title], size=12.1, weight="700", color="#17202A"),
    ]
    if lines:
        out.append(text_block(x + w / 2, y + 43, lines, size=10.2, color="#43505C", leading=13))
    return "\n".join(out)


def arrow(x1, y1, x2, y2, color="#53606C", width=2.0, dashed=False):
    dash = ' stroke-dasharray="6 5"' if dashed else ""
    return (
        f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
        f'stroke-width="{width}" stroke-linecap="round" marker-end="url(#arrow)"{dash}/>'
    )


def build_svg():
    blue_fill, blue = "#EAF2F9", OI["blue"]
    green_fill, green = "#EAF6F1", OI["green"]
    orange_fill, orange = "#FFF3E2", "#B98200"
    purple_fill, purple = "#F3EAF7", "#9C4F86"
    red_fill, red = "#FDEEEA", OI["vermillion"]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="7.2in" height="4.0in" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, sans-serif">',
        '<defs>',
        '<marker id="arrow" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        '<path d="M 0 0 L 10 5 L 0 10 z" fill="#53606C"/>',
        '</marker>',
        '<marker id="arrow-red" viewBox="0 0 10 10" refX="8.4" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">',
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{red}"/>',
        '</marker>',
        '</defs>',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>',
        '<g transform="translate(0, -25)">',
    ]

    # Loop nodes and directed edges.
    parts += [
        node(35, 55, 190, 76, blue_fill, blue, "image + δ", ["current candidate"]),
        node(495, 55, 190, 76, green_fill, green, "8-member surrogate ensemble", ["+ CLIP text anchor"]),
        node(495, 240, 190, 76, orange_fill, orange, "per-term normalized", ["equal-vote gradient sum"]),
        node(35, 240, 190, 76, purple_fill, purple, "momentum signed step", ["cosine decay"]),
        arrow(225, 93, 491, 93),
        arrow(590, 135, 590, 236),
        arrow(495, 278, 229, 278),
        arrow(130, 240, 130, 135),
    ]

    # Edge semantics.
    parts += [
        text_block(360, 84, ["score"], size=9.2, color="#687382"),
        text_block(608, 188, ["gradients"], size=9.2, color="#687382", anchor="start"),
        text_block(360, 269, ["direction"], size=9.2, color="#687382"),
        text_block(112, 188, ["apply"], size=9.2, color="#687382", anchor="end"),
        '<rect x="306" y="165" width="108" height="36" rx="18" fill="#FFFFFF" stroke="#C9D0D8" stroke-width="1.1"/>',
        text_block(360, 188, ["60 iterations"], size=12.5, weight="700", color="#303A44"),
    ]

    # Epsilon controller, outside the main cycle but feeding the update node.
    parts += [
        f'<rect x="260" y="331" width="230" height="76" rx="10" fill="{red_fill}" stroke="{red}" stroke-width="1.7"/>',
        text_block(375, 352, ["ε controller"], size=11.8, weight="700", color="#6E2B17"),
        text_block(375, 369, ["all fooled: shrink ×0.88", "any recovers: grow ×1.12", "keep-best candidate"], size=9.3, color="#6E463B", leading=13),
        f'<path d="M 335 333 C 302 321, 263 326, 220 307" fill="none" stroke="{red}" stroke-width="1.8" stroke-linecap="round" marker-end="url(#arrow-red)"/>',
    ]

    parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def main():
    svg_path = FIGDIR / "fig_mechanism.svg"
    png_path = FIGDIR / "fig_mechanism.png"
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
