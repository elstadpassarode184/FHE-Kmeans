import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from fonts import register_fonts
from reportlab.pdfgen import canvas


OUTPUT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "normalization.csv"
DEFAULT_OUTPUT = OUTPUT_DIR / "figures" / "normalization_phase3.pdf"
DATASETS = (
    ("iris", "Iris"), ("wine", "Wine"),
    ("breast_cancer", "Breast Cancer"), ("twodiamonds", "TwoDiamonds"),
)

# 沿用图5绘图源的填充色、文字色、网格色及中西文字体。
INK = colors.HexColor("#192c39")
MUTED = colors.HexColor("#455969")
GRID = colors.HexColor("#c7d1d6")
BLUE = colors.HexColor("#25617e")
PALE = colors.HexColor("#bccdd2")
SERIES = (
    ("training_seconds", "Five-iteration training", BLUE, -18),
    ("process_wall_seconds", "Full process", PALE, 18),
)
MARKER_RADIUS = 1.65


@dataclass
class Observation:
    mean_change: float
    pairs: dict[int, float]


def read_data(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {}
    for dataset, _ in DATASETS:
        for scope, _, _, _ in SERIES:
            subset = [r for r in rows if (r["dataset"], r["scope"]) == (dataset, scope)]
            summary, = [r for r in subset if r["type"] == "ratio_of_means"]
            pair_rows = [r for r in subset if r["type"] == "pair"]
            points = {int(r["repeat"]): float(r["change_pct"]) for r in pair_rows}
            if not points or len(points) != len(pair_rows):
                raise ValueError(f"配对重复编号缺失或重复：{dataset}, {scope}")
            # 柱高直接读取源文件的全精度均值比，同时核对两臂的均值与符号方向。
            mean_change = float(summary["change_pct"])
            expected = 100 * (float(summary["joint_seconds"]) / float(summary["legacy_seconds"]) - 1)
            if not math.isclose(mean_change, expected, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError(f"变化率与两臂均值不符：{dataset}, {scope}")
            groups[dataset, scope] = Observation(mean_change, points)
        if groups[dataset, "training_seconds"].pairs.keys() != groups[dataset, "process_wall_seconds"].pairs.keys():
            raise ValueError(f"两个计时范围的重复编号不一致：{dataset}")
    return groups


def label(page, x, y, text, size, *, align="left", face="FigureSans", color=INK):
    page.setFillColor(color)
    page.setFont(face, size)
    draw = {"left": page.drawString, "center": page.drawCentredString, "right": page.drawRightString}
    draw[align](x, y, text)


def pair_circle(page, x, y):
    page.setStrokeColor(MUTED)
    page.setFillColor(colors.white)
    page.setLineWidth(0.72)
    page.circle(x, y, MARKER_RADIUS, fill=1, stroke=1)


BAR_HALF_WIDTH = 12
PLOT_BOTTOM, PLOT_TOP = 38, 201
PANEL_WIDTH = 236


def value_label(page, x, y, text, align="center"):
    size = 8.5
    width = pdfmetrics.stringWidth(text, "FigureSans", size)
    left = {"left": x, "center": x - width / 2, "right": x - width}[align]
    # 只在文字身后让开细网格线，端点与观测标记保持原位。
    page.setFillColor(colors.white)
    page.rect(left - 0.7, y - 0.8, width + 1.4, size * 0.8 + 1.2, stroke=0, fill=1)
    label(page, x, y, text, size, align=align, face="FigureSans")


def mean_diamond(page, x, y):
    """在真实柱端绘制实心菱形。细白边使其在深色柱和零线上可辨。"""
    radius = 2.65
    path = page.beginPath()
    path.moveTo(x, y + radius)
    path.lineTo(x + radius, y)
    path.lineTo(x, y - radius)
    path.lineTo(x - radius, y)
    path.close()
    page.saveState()
    page.setFillColor(INK)
    page.setStrokeColor(colors.white)
    page.setLineWidth(0.45)
    page.drawPath(path, stroke=1, fill=1)
    page.restoreState()


def draw_panel(page, groups, panel, datasets, left, low, high, step):
    right = left + PANEL_WIDTH
    scale = (PLOT_TOP - PLOT_BOTTOM) / (high - low)
    zero = PLOT_BOTTOM - low * scale
    label(page, left, PLOT_TOP + 8, panel, 10, face="FigureSansBold")

    page.setLineWidth(0.45)
    page.setStrokeColor(GRID)
    page.line(left, PLOT_BOTTOM, left, PLOT_TOP)
    for tick in range(low, high + 1, step):
        y = zero + tick * scale
        page.setStrokeColor(MUTED if tick == 0 else GRID)
        page.setLineWidth(0.85 if tick == 0 else 0.45)
        # 零线的上沿贴近零刻度，便于分辨接近零的正值柱。
        line_y = y - 0.425 if tick == 0 else y
        page.line(left, line_y, right, line_y)
        tick_label = f"+{tick}" if tick > 0 else str(tick)
        label(page, left - 5, y - 2.7, tick_label, 8, align="right", face="FigureSans", color=MUTED)

    side_padding = 10
    group_width = (PANEL_WIDTH - 2 * side_padding) / len(datasets)
    for index, (dataset, name) in enumerate(datasets):
        center = left + side_padding + (index + 0.5) * group_width
        repeats = sorted(groups[dataset, "training_seconds"].pairs)
        for scope, _, color, offset in SERIES:
            obs = groups[dataset, scope]
            change = obs.mean_change
            if any(value < low or value > high for value in (change, *obs.pairs.values())):
                raise ValueError(f"{dataset}, {scope} 的数据超出图轴范围")
            x = center + offset
            delta = change * scale
            tip = zero + delta
            page.setFillColor(color)
            page.rect(x - BAR_HALF_WIDTH, min(zero, tip), BAR_HALF_WIDTH * 2, abs(delta),
                      fill=1, stroke=0)

            for i, repeat in enumerate(repeats):
                # 单对观测恰好等于均值比，只横移圆点，让两种符号都可见。
                jitter = 7.3 if len(repeats) == 1 else (i - (len(repeats) - 1) / 2) * 7.3
                pair_circle(page, x + jitter, zero + obs.pairs[repeat] * scale)

            text = f"{change:+.2f}%"
            if abs(delta) < 1:
                # 近零时引线连接真实端点与数值标签，随后将菱形绘在引线上层。
                page.setStrokeColor(MUTED)
                page.setLineWidth(0.5)
                page.line(x, tip, x + BAR_HALF_WIDTH + 5, tip + math.copysign(5, delta))
                label_y = tip + 7.0 if delta >= 0 else tip - 12.8
                value_label(page, right - 1.0, label_y, text, align="right")
            elif change < 0 and (tip - 11 < PLOT_BOTTOM + 1 or
                                 (len(repeats) > 1 and abs(change) < 1)):
                # 给近零处的三次观测及最低的柱端留出空间。
                value_label(page, x - BAR_HALF_WIDTH - 3.5, tip - 2.8, text, align="right")
            else:
                value_label(page, x, tip + 5.2 if change > 0 else tip - 10.8, text)
            mean_diamond(page, x, tip)

        label(page, center, 19, name, 9.4, align="center", face="FigureSans")
        label(page, center, 6, f"({len(repeats)})", 8, align="center", face="FigureSans", color=MUTED)


def draw_figure(groups, target):
    width, height = 550, 248
    page = canvas.Canvas(str(target), pagesize=(width, height), invariant=1, initialFontName="FigureSans")
    page.setTitle("Change in elapsed time with joint normalization")
    label(page, 9, height - 12, "Change in elapsed time (%)", 10)
    label(page, 9, height - 24, "Joint vs. per-cluster normalization", 8.4)

    for x, (_, title, color, _) in zip((165, 287), SERIES):
        page.setFillColor(color)
        page.rect(x, height - 16, 12, 7, fill=1, stroke=0)
        label(page, x + 17, height - 17, title, 9)
    mean_diamond(page, 366, height - 12.5)
    label(page, 374, height - 17, "Ratio of means − 1", 9)
    pair_circle(page, 467, height - 12.5)
    label(page, 475, height - 17, "Paired change", 9)

    draw_panel(page, groups, "(a)", DATASETS[:2], left=28, low=-7, high=3, step=1)
    draw_panel(page, groups, "(b)", DATASETS[2:], left=304, low=-10, high=9, step=2)
    page.showPage()
    page.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    register_fonts()
    groups = read_data(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw_figure(groups, args.output)


if __name__ == "__main__":
    main()
