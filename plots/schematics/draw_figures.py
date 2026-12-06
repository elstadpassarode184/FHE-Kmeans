"""Redraw the two frozen schematics in English. Run with Python and ReportLab."""
from math import hypot
from pathlib import Path

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

OUT = Path(__file__).resolve().parent
FONT = "Vera"
INK = HexColor("#183249")
EDGE = HexColor("#4b677c")
FILL = HexColor("#edf3f7")


def new_figure(filename, height, title):
    canvas = Canvas(str(OUT / filename), pagesize=(250, height), invariant=True, initialFontName=FONT)
    canvas.setTitle(title)
    canvas.setCreator("ReportLab vector drawing")
    canvas.setAuthor("")
    return canvas


def box(canvas, x, y, width, height):
    canvas.setStrokeColor(EDGE)
    canvas.setFillColor(FILL)
    canvas.setLineWidth(0.7)
    canvas.roundRect(x, y, width, height, 2.3, fill=1, stroke=1)


def label(canvas, x, y, lines, size=7.6):
    canvas.setFillColor(INK)
    canvas.setFont(FONT, size)
    leading = size * 1.18
    baseline = y + leading * (len(lines) - 1) / 2 - size * 0.34
    for line in lines:
        canvas.drawCentredString(x, baseline, line)
        baseline -= leading


def arrow(canvas, start, end):
    x0, y0 = start
    x1, y1 = end
    length = hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    bx, by = x1 - 3.6 * ux, y1 - 3.6 * uy
    canvas.setStrokeColor(EDGE)
    canvas.setFillColor(EDGE)
    canvas.setLineWidth(0.7)
    canvas.line(x0, y0, bx, by)
    path = canvas.beginPath()
    path.moveTo(x1, y1)
    path.lineTo(bx - 1.6 * uy, by + 1.6 * ux)
    path.lineTo(bx + 1.6 * uy, by - 1.6 * ux)
    path.close()
    canvas.drawPath(path, stroke=0, fill=1)


def iteration_flow():
    canvas = new_figure("iteration_flow.pdf", 116, "Encrypted Gaussian-weighted updates")
    # The preparation and output boxes occupy the top row of the frozen figure.
    for x, y, w, h, lines in [
        (4, 85, 100, 29, ["Preprocess and initialize", "Set parameters", "and encrypt"]),
        (144, 85, 103, 29, ["Return encrypted centroids", "Decrypt and evaluate", "after training"]),
        (7, 47, 94, 19, ["Compute distances", "and weights"]),
        (148, 47, 95, 19, ["Iteration budget", "reached?"]),
        (2, 2, 104, 21, ["Accumulate weighted", "statistics and normalize"]),
        (143, 2, 105, 21, ["Apply the relaxed update", "and refresh centroids"]),
    ]:
        box(canvas, x, y, w, h)
        label(canvas, x + w / 2, y + h / 2, lines, 7.25)
    for start, end in [
        ((54, 85), (54, 66)), ((54, 47), (54, 23)),
        ((106, 12.5), (143, 12.5)), ((195.5, 23), (195.5, 47)),
        ((148, 56.5), (101, 56.5)), ((195.5, 66), (195.5, 85)),
    ]:
        arrow(canvas, start, end)
    label(canvas, 124, 62.3, ["No"], 7.25)
    label(canvas, 205.2, 75, ["Yes"], 7.25)
    canvas.showPage()
    canvas.save()


def coordinate(canvas, x, y, indices):
    # Set a true subscript so x_ij reads the same way as in the text.
    canvas.setFillColor(INK)
    canvas.setFont(FONT, 8.5)
    canvas.drawString(x, y, "x")
    canvas.setFont(FONT, 6.2)
    canvas.drawString(x + 5.1, y - 1.7, indices)


def feature_packing():
    canvas = new_figure("feature_packing.pdf", 93, "Feature-wise packing")
    box(canvas, 2, 24, 65, 45)
    label(canvas, 34.5, 61.4, ["Sample matrix"], 7.6)
    for row_index, baseline in enumerate([49, 39, 29], start=1):
        for col_index, x in enumerate([15, 39], start=1):
            coordinate(canvas, x, baseline, f"{row_index}{col_index}")
    for feature, bottom in [(1, 64), (2, 2)]:
        box(canvas, 134, bottom, 114, 27)
        label(canvas, 191, bottom + 19.5, [f"Feature ciphertext C{feature}"], 7.6)
        for sample, x in enumerate([146, 173, 200], start=1):
            coordinate(canvas, x, bottom + 5.1, f"{sample}{feature}")
        label(canvas, 230, bottom + 8, ["0"], 8.5)
        for x in [165.3, 192.3, 219.3]:
            canvas.setStrokeColor(INK)
            canvas.setLineWidth(0.55)
            canvas.line(x, bottom + 3.2, x, bottom + 12.3)
        arrow(canvas, (67, 46.5), (134, bottom + 13.5))
    canvas.showPage()
    canvas.save()


if __name__ == "__main__":
    font_path = Path(reportlab.__file__).parent / "fonts" / "Vera.ttf"
    pdfmetrics.registerFont(TTFont(FONT, str(font_path)))
    iteration_flow()
    feature_packing()
