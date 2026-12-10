"""Run every examples/plot_*.py headless and save the figure each draws to
docs/_static/examples/<script name>.png, the images of docs/examples.rst.

    python docs/make_figures.py
"""

import runpy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_static" / "examples"
OUT.mkdir(parents=True, exist_ok=True)

plt.show = lambda *args, **kwargs: None

for script in sorted((ROOT.parent / "examples").glob("plot_*.py")):
    plt.close("all")
    runpy.run_path(str(script), run_name="__main__")
    png = OUT / f"{script.stem}.png"
    plt.gcf().savefig(png, dpi=110)
    print(f"{script.name} -> {png.relative_to(ROOT.parent)}")
