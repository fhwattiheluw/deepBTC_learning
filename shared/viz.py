"""
viz.py — gaya grafik bersama untuk laporan evaluasi & simulasi.

Palet kategorikal dipakai dalam urutan tetap (tidak diputar), satu sumbu y per
grafik, grid resesif, label langsung pada seri. Tidak memakai sumbu ganda.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")                      # aman untuk server / tanpa display
import matplotlib.pyplot as plt            # noqa: E402

# palet kategorikal (urutan tetap)
S1 = "#257de0"   # biru      — seri utama (strategi / equity)
S2 = "#f47230"   # oranye    — seri pembanding (buy & hold)
S3 = "#00b894"   # aqua
GOOD = "#008a17"  # hijau    — profit / status baik
BAD = "#ec4647"   # merah    — loss / stop loss
NEUTRAL = "#9c9c9c"

TEXT = "#191919"
TEXT_2 = "#666666"
SURFACE = "#ffffff"
GRID = "#e6e6e6"
SEQ_HUE = "Blues"   # sequential satu hue untuk confusion matrix


def style_axes(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(SURFACE)
    if title:
        ax.set_title(title, color=TEXT, fontsize=12, fontweight="bold", loc="left", pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=8.5)


def new_figure(width: float = 11.0, height: float = 5.0):
    fig, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE, dpi=130)
    return fig, ax


def save(fig, path) -> None:
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
