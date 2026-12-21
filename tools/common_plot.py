"""Shared plotting helpers: palette, style, figure-data sidecars."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Categorical slots 1-4 of the validated default palette (light surface),
# always assigned in this fixed order. Text uses neutral inks, never series colour.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = [BLUE, ORANGE, AQUA, YELLOW]
MARKERS = ["o", "s", "^", "D"]          # secondary encoding: identity never colour-only
INK, INK2, GRID = "#191919", "#666666", "#efefef"

def style():
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "regular", "axes.titlesize": 12,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6, "figure.dpi": 100, "savefig.dpi": 160,
    })

def save(fig, out_dir: Path, name: str, data):
    """Save PNG and the exact plotted numbers (figure_data/<name>.csv) for verification."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figure_data").mkdir(exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.95) if fig._suptitle is not None else None)
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)
    data.to_csv(out_dir / "figure_data" / f"{name}.csv", index=False)
