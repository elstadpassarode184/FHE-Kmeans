from pathlib import Path

import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


def register_fonts():
    # The same TrueType files ship with ReportLab on all supported platforms.
    fonts = Path(reportlab.__file__).resolve().parent / "fonts"
    for name, filename in (("FigureSans", "Vera.ttf"), ("FigureSansBold", "VeraBd.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
