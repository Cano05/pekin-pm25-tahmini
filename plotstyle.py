"""Rapordaki tüm grafiklerin ortak görünümü (Word sayfasında 16 cm genişlik)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

FIG = Path(__file__).parent / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
# Her modelin rengi bütün grafiklerde aynı kalır.
MODEL_COLORS = {"CNN": BLUE, "BiLSTM": ORANGE, "CNN-BiLSTM": AQUA, "CNN-BiLSTM-Attention": YELLOW}
SPLIT_COLORS = {"Eğitim": BLUE, "Doğrulama": ORANGE, "Test": AQUA}
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#257de0", "#efefef", "#ec4647"])
WIDTH = 6.3  # inç = 16 cm

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 220, "font.size": 9.5, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9.5,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "legend.frameon": False,
    "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "lines.linewidth": 1.8, "figure.constrained_layout.use": True,
})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("kaydedildi:", name)
