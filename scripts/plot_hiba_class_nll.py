"""Render the manuscript forest plot from the recorded HIBA bootstrap summary.

Run python scripts/plot_hiba_class_nll.py with ReportLab installed.
The input CSV transcribes the six-decimal values in the saved Colab output.
Raw replay artifacts are documented in README.md.
"""
import csv
from pathlib import Path

import reportlab
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics import renderPDF
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.lib.colors import HexColor

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "paper" / "figures"
with (FIGURES / "hiba_class_nll.csv").open(newline="") as stream:
    rows = {(r["cohort"], r["contrast"]): r for r in csv.DictReader(stream)}

font_path = Path(reportlab.__file__).resolve().parent / "fonts" / "Vera.ttf"
pdfmetrics.registerFont(TTFont("PlotFont", str(font_path)))
plot = Drawing(400, 205)
left, right = 137, 385
minimum, maximum = -0.02, 0.055

def x_position(value):
    return left + (float(value) - minimum) * (right - left) / (maximum - minimum)

plot.add(Line(left, 39, right, 39, strokeColor=HexColor("#777777"), strokeWidth=0.6))
plot.add(Line(x_position(0), 45, x_position(0), 164,
              strokeColor=HexColor("#777777"), strokeWidth=0.6, strokeDashArray=[3, 3]))
for value, label in [(-0.02, "-0.02"), (0, "0"), (0.02, "+0.02"), (0.04, "+0.04")]:
    x = x_position(value)
    plot.add(Line(x, 36, x, 39, strokeColor=HexColor("#777777"), strokeWidth=0.6))
    plot.add(String(x, 23, label, textAnchor="middle", fontName="PlotFont", fontSize=10))
plot.add(String((left + right) / 2, 5, "Paired NLL difference (nats per image)",
                textAnchor="middle", fontName="PlotFont", fontSize=10))

for index, (cohort, label, color_hex, offset) in enumerate([
    ("wide", "Wide", "#174f79", 4),
    ("conservative", "Conservative", "#a4571e", -4),
]):
    color = HexColor(color_hex)
    legend_x = 166 + index * 92
    plot.add(Line(legend_x - 14, 185, legend_x - 3, 185, strokeColor=color))
    plot.add(String(legend_x, 182, label, fontName="PlotFont", fontSize=10, fillColor=color))
    for contrast, label, center in [
        ("mel", "Melanoma", 145),
        ("nv", "Nevus", 105),
        ("mel_minus_nv", "Melanoma minus nevus", 65),
    ]:
        if index == 0:
            plot.add(String(left - 10, center - 4, label, textAnchor="end",
                            fontName="PlotFont", fontSize=10))
        row = rows[(cohort, contrast)]
        low, high, mean = [x_position(row[key]) for key in ("CI_low", "CI_high", "delta")]
        y = center + offset
        plot.add(Line(low, y, high, y, strokeColor=color, strokeWidth=1))
        for x in (low, high):
            plot.add(Line(x, y - 3, x, y + 3, strokeColor=color, strokeWidth=1))
        if cohort == "wide":
            plot.add(Circle(mean, y, 2.5, strokeColor=color, fillColor=color))
        else:
            plot.add(Rect(mean - 2.3, y - 2.3, 4.6, 4.6, strokeColor=color, fillColor=color))

renderPDF.drawToFile(plot, str(FIGURES / "hiba_class_nll.pdf"))
