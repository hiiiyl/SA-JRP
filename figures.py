import argparse
import json
import os
import sys
from pathlib import Path

from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from plots import draw_dispatch_scene, draw_external_baselines, draw_interventions, draw_plot


class FigureCanvas(Canvas):
    fonts = {"Helvetica": "TNR", "Helvetica-Bold": "TNR-B", "Times-Roman": "TNR",
             "Times-Italic": "TNR-I", "Times-Bold": "TNR-B"}

    def setFont(self, name, size, *args, **kwargs):
        return super().setFont(self.fonts.get(name, name), size, *args, **kwargs)

    @staticmethod
    def label(text):
        return text.replace("Revised only","Proposed only").replace("Prior only","Baseline only").replace("ticks","steps").replace("/tick","/step")

    def drawString(self, x, y, text, *args, **kwargs):
        return super().drawString(x, y, self.label(text), *args, **kwargs)

    def drawCentredString(self, x, y, text, *args, **kwargs):
        return super().drawCentredString(x, y, self.label(text), *args, **kwargs)


def render(data, folder, fonts):
    for name, filename in (("TNR","times.ttf"), ("TNR-B","timesbd.ttf"), ("TNR-I","timesi.ttf")):
        pdfmetrics.registerFont(TTFont(name,str(fonts / filename)))
    folder.mkdir(parents=True, exist_ok=True)
    panels = [
        ("scene",165,0,draw_dispatch_scene,data["scene"]),
        ("conditions",185,27,draw_plot,data),
        ("dispatch",170,27,draw_external_baselines,data["external"]),
        ("interventions",215,17,draw_interventions,data["interventions"]),
        ("orders",185,27,draw_plot,data),
    ]
    for number,(name,height,trim,draw,values) in enumerate(panels,1):
        canvas = FigureCanvas(str(folder / f"figure-{number}.pdf"), pagesize=(498,height-trim), invariant=True)
        canvas.translate(0,-trim)
        if draw is draw_plot:
            draw(canvas,name,values)
        else:
            draw(canvas,values)
        canvas.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis",type=Path,default=ROOT / "analysis/city.json")
    parser.add_argument("--out",type=Path,default=ROOT / "figures")
    parser.add_argument("--fonts",type=Path,default=Path(os.environ.get("WINDIR","C:/Windows")) / "Fonts")
    args=parser.parse_args()
    render(json.loads(args.analysis.read_bytes()),args.out,args.fonts)
