"""Mimari şemaları; boyutlar seçilen pencere ve ayarlardan okunur. Çalıştır: python architecture.py"""
import json

from matplotlib.patches import FancyBboxPatch

from data import HORIZON, Data
from plotstyle import INK, MODEL_COLORS, MUTED, WIDTH, plt, save
from train import MODELS, OURS, RESULTS, build, chosen_window

N = len(Data("cpu").features)
W = chosen_window()
CFG = {n: json.loads((RESULTS / f"optuna_{n}.json").read_text(encoding="utf-8"))["best"] for n in MODELS}
GRAY, ATT = "#f1f1f1", "#fde3b0"


def box(ax, x, y, w, h, text, color=GRAY, bold=False, size=8.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=color, ec=MUTED, lw=0.9))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK, fontweight="bold" if bold else None)


def arrow(ax, start, end, text=None, style="-|>", rad=0.0):
    ax.annotate("", end, start, arrowprops=dict(arrowstyle=style, color=MUTED, lw=1.3, shrinkA=0, shrinkB=0,
                                                connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((start[0] + end[0]) / 2 + 0.08, (start[1] + end[1]) / 2, text, fontsize=9.5, color=MUTED, va="center")


def canvas(height, xmax, ymax):
    fig, ax = plt.subplots(figsize=(WIDTH, height))
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.25, ymax)
    ax.axis("off")
    return fig, ax


# 1) Dört model yan yana: aynı katman aynı hizada
fig, ax = canvas(5.2, 8.4, 7.4)
for i, name in enumerate(MODELS):
    c, x = CFG[name], 1.05 + i * 2.1
    conv = f"1D-CNN\n{'3 katman, ' if name == 'CNN' else ''}{c['filters']} filtre\nçekirdek {c['kernel']}"
    layers = {
        5.2: conv if "CNN" in name else None,
        4.0: f"BiLSTM\n2 x {c['hidden']}" if "BiLSTM" in name else None,
        2.8: "ATTENTION" if name == OURS else ("12 dilime\nortalama" if name == "CNN" else None),
    }
    steps = [(6.3, f"Girdi\n{W} saat x {N}", GRAY, False)]
    steps += [(y, t, ATT if t == "ATTENTION" else MODEL_COLORS[name] + "40", t == "ATTENTION")
              for y, t in layers.items() if t]
    steps += [(1.6, f"Tam bağlı\n{2 * c['hidden']} nöron", GRAY, False), (0.5, f"Çıktı\n{HORIZON} saat", GRAY, False)]
    for y, text, color, bold in steps:
        box(ax, x, y, 1.8, 0.82, text, color, bold)
    for (y1, *_), (y2, *_) in zip(steps, steps[1:]):
        arrow(ax, (x, y1 - 0.41), (x, y2 + 0.41))
    params = sum(p.numel() for p in build(name, N, c).parameters())
    title = name.replace("-Attention", "-\nAttention")
    ax.text(x, 7.35, title, ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(x, -0.12, f"{params:,} parametre".replace(",", "."), ha="center", va="center", fontsize=8, color=MUTED)
save(fig, "24_dort_mimari")

# 2) Önerilen hibrit, tensör boyutlarıyla
c = CFG[OURS]
F, H = c["filters"], c["hidden"]
fig, ax = canvas(5.9, 8.4, 9.4)
ax.set_ylim(0.6, 9.4)
box(ax, 2.7, 8.9, 3.6, 0.8, f"Girdi: son {W} saat\n{N} özellik", size=10.5)
arrow(ax, (2.7, 8.5), (2.7, 7.9), f"{W} x {N}")
box(ax, 2.7, 7.5, 3.6, 0.8, f"1D-CNN: {F} filtre, çekirdek {c['kernel']}\nReLU + dropout {c['dropout']:.2f}", MODEL_COLORS["CNN"] + "33", size=10.5)
arrow(ax, (2.7, 7.1), (2.7, 6.5), f"{W} x {F}")
box(ax, 2.7, 6.1, 3.6, 0.8, f"BiLSTM: ileri {H} + geri {H}", MODEL_COLORS["BiLSTM"] + "33", size=10.5)
arrow(ax, (3.6, 5.7), (4.9, 4.75))
ax.text(4.45, 5.4, f"her saatin çıktısı: {W} x {2 * H}", fontsize=9.5, color=MUTED)
arrow(ax, (1.5, 5.7), (1.5, 2.55))
ax.text(1.42, 4.2, f"son durum\n{2 * H}", fontsize=9.5, color=MUTED, ha="right", va="center")
arrow(ax, (1.5, 4.0), (3.35, 4.0))
ax.text(2.45, 4.12, "sorgu", fontsize=9.5, color=MUTED, ha="center")
box(ax, 5.8, 3.95, 4.9, 1.6, "", ATT)
ax.text(5.8, 4.42, "ATTENTION", ha="center", va="center", fontsize=12, fontweight="bold")
ax.text(5.8, 3.95, "puan = v · tanh(W·saat çıktısı + U·son durum)", ha="center", va="center", fontsize=9.5)
ax.text(5.8, 3.5, f"ağırlık = softmax(puan), {W} saatin toplamı 1", ha="center", va="center", fontsize=9.5)
arrow(ax, (5.0, 3.15), (3.9, 2.55))
ax.text(4.7, 2.75, f"ağırlıklı toplam (bağlam): {2 * H}", fontsize=9.5, color=MUTED)
box(ax, 2.7, 2.15, 3.6, 0.8, f"Birleştir: son durum + bağlam\n{4 * H}", size=10.5)
arrow(ax, (2.7, 1.75), (2.7, 1.4))
box(ax, 2.7, 1.05, 3.6, 0.7, f"Tam bağlı {2 * H} + ReLU + dropout", size=10.5)
arrow(ax, (4.5, 1.05), (5.4, 1.05))
box(ax, 6.7, 1.05, 2.6, 0.7, f"Çıktı: sonraki {HORIZON} saatin\nPM2.5 değeri", size=10.5)
save(fig, "25_hibrit_mimari")
