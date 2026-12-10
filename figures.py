import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from plots import draw_external_baselines, draw_interventions, draw_plot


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


def draw_scene(data, destination):
    heights = np.asarray(data["building_heights"])
    buildings = np.asarray(data["building_mask"], dtype=bool)
    positions = np.asarray(data["positions"])
    pickups = np.asarray(data["pickups"])
    colors = ["#e5e7da", "#afb99f", "#74876e", "#415b4b", "#293f33"]
    height_scale = LinearSegmentedColormap.from_list("height", colors)
    with mpl.rc_context({"font.family": "Times New Roman", "pdf.fonttype": 42,
                         "font.size": 10, "axes.linewidth": 0.6}):
        fig, (city, motion) = plt.subplots(1, 2, figsize=(8.3, 4.75))
        fig.subplots_adjust(left=0.066, right=0.98, bottom=0.19, top=0.92, wspace=0.20)
        image = city.imshow(np.ma.masked_where(~buildings, heights), vmin=2, vmax=7,
                            cmap=height_scale, interpolation="nearest")
        motion.imshow(buildings, cmap=ListedColormap(["white", "#d5d8d0"]),
                      interpolation="nearest")
        for axis, title in ((city, "(a)  Urban geometry and initial deployment"),
                            (motion, "(b)  Released pickups and fleet motion")):
            axis.set_title(title, fontsize=11, color="black")
            axis.set(xlim=(-0.5, 59.5), ylim=(59.5, -0.5), xticks=[0, 15, 30, 45, 59],
                     yticks=[0, 15, 30, 45, 59], xlabel="Grid x", ylabel="Grid y")
            axis.tick_params(length=3)
        city.scatter(*positions[0].T, marker="^", c="#39253b", edgecolors="white",
                     linewidths=0.45, s=19, zorder=5)
        for trace in positions.transpose(1, 0, 2):
            motion.plot(*trace.T, color="#873b53", lw=0.95, alpha=0.88)
        motion.scatter(*pickups.T, marker="o", facecolors="white", edgecolors="#946418",
                       linewidths=0.85, s=16, zorder=4)
        motion.scatter(*positions[-1].T, c="#602238", s=8, zorder=5)
        bar_axis = fig.add_axes([0.10, 0.078, 0.15, 0.018])
        bar = fig.colorbar(image, cax=bar_axis, orientation="horizontal", ticks=[2, 4, 6, 7])
        bar.ax.tick_params(length=2, labelsize=8)
        bar.set_label("Building height (grid units)", fontsize=9, labelpad=1)
        handles = [Line2D([], [], ls="", marker="^", color="#39253b"),
                   Line2D([], [], ls="", marker="o", mfc="white", color="#946418"),
                   Line2D([], [], color="#873b53"),
                   Line2D([], [], ls="", marker=".", color="#602238")]
        labels = ["Initial UAV", "Pickup site", "Executed path", f"UAV at step {len(positions) - 1}"]
        fig.legend(handles, labels, loc="center", bbox_to_anchor=(0.646, 0.077), ncol=4,
                   frameon=False, fontsize=9, columnspacing=1, handlelength=1.4)
        fig.savefig(destination, dpi=230, bbox_inches="tight", pad_inches=0.08)
        plt.close(fig)


def render(data, folder, fonts):
    for name, filename in (("TNR","times.ttf"), ("TNR-B","timesbd.ttf"), ("TNR-I","timesi.ttf")):
        pdfmetrics.registerFont(TTFont(name,str(fonts / filename)))
        font_manager.fontManager.addfont(fonts / filename)
    folder.mkdir(parents=True, exist_ok=True)
    draw_scene(data["scene"], folder / "figure-1.pdf")
    panels = [
        ("conditions",185,27,draw_plot,data),
        ("dispatch",170,27,draw_external_baselines,data["external"]),
        ("interventions",215,17,draw_interventions,data["interventions"]),
        ("orders",185,27,draw_plot,data),
    ]
    for number,(name,height,trim,draw,values) in enumerate(panels,3):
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
