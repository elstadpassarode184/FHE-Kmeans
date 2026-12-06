"""Render the native LaTeX artwork for Figures 3 and 4 as tightly cropped vector PDFs."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import pdfplumber
from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--class-file", type=Path, help="Path to elsarticle.cls from the manuscript source.")
    args = parser.parse_args()
    src = Path(__file__).resolve().parents[1] / "plots" / "layouts"
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        temp = Path(scratch)
        if args.class_file:
            shutil.copyfile(args.class_file, temp / "elsarticle.cls")
        for n in (3, 4):
            name = f"Figure_{n}"
            shutil.copyfile(src / (name + ".tex"), temp / (name + ".tex"))
            subprocess.run(["xelatex", "-interaction=batchmode", "-halt-on-error", name + ".tex"], cwd=temp, check=True)
            raw = temp / (name + ".pdf")
            with pdfplumber.open(raw) as pdf:
                page, = pdf.pages
                ink = page.chars + page.lines + page.rects + page.curves
                box = [min(o["x0"] for o in ink)-2, min(o["y0"] for o in ink)-2,
                       max(o["x1"] for o in ink)+2, max(o["y1"] for o in ink)+2]
            writer = PdfWriter()
            page = writer.add_page(PdfReader(raw).pages[0])
            page.mediabox = RectangleObject(box)
            page.cropbox = RectangleObject(box)
            writer.add_metadata({"/Title":f"Figure {n}"})
            with (args.output / (name + ".pdf")).open("wb") as stream:
                writer.write(stream)

if __name__ == "__main__":
    main()
