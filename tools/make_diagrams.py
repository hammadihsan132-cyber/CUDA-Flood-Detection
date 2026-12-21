#!/usr/bin/env python3
"""Draws the architecture / decomposition / memory diagrams used in the report and slides."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from common_plot import BLUE, ORANGE, AQUA, YELLOW, INK, INK2

OUT = Path(__file__).resolve().parents[1] / "docs" / "report" / "figures"

def box(ax, x, y, w, h, text, fc, fs=9, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#808080", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc)

def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.4))

def architecture():
    fig, ax = plt.subplots(figsize=(11, 5.6)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")
    ax.text(5.5, 5.35, "System architecture: one input image, two independent implementations, one comparison", ha="center", fontsize=12)
    box(ax, 0.2, 2.3, 1.6, 1.0, "Input image\n(JPEG/PNG, BGR)\nvalidated", "#e8e8e8")
    # CPU lane
    ax.text(2.2, 4.85, "CPU reference (C++17, optional OpenMP)", fontsize=10, color=INK2)
    for i, t in enumerate(["HSV\nthreshold", "erode", "dilate", "dilate", "erode", "highlight"]):
        box(ax, 2.2 + i * 1.12, 3.95, 0.95, 0.75, t, "#cfe3fa", fs=8)
        if i: arrow(ax, 2.2 + i * 1.12 - 0.17, 4.32, 2.2 + i * 1.12, 4.32)
    # GPU lane
    ax.text(2.2, 2.2, "CUDA implementation (one thread per pixel)", fontsize=10, color=INK2)
    box(ax, 2.2, 1.35, 0.95, 0.75, "H2D\ncopy", "#f9d3c0", fs=8)
    labels = ["threshold\nkernel", "erode\nkernel", "dilate\nkernel", "dilate\nkernel", "erode\nkernel", "highlight\nkernel"]
    for i, t in enumerate(labels):
        box(ax, 3.3 + i * 1.0, 1.35, 0.88, 0.75, t, "#fbe7c0" if i not in (0, 5) else "#fbe7c0", fs=7.5)
    box(ax, 9.35, 1.35, 0.95, 0.75, "D2H\ncopy", "#f9d3c0", fs=8)
    arrow(ax, 3.15, 1.72, 3.3, 1.72)
    for i in range(5): arrow(ax, 3.3 + i * 1.0 + 0.88, 1.72, 3.3 + (i + 1) * 1.0, 1.72)
    arrow(ax, 9.18, 1.72, 9.35, 1.72)
    arrow(ax, 1.8, 2.95, 2.2, 4.1); arrow(ax, 1.8, 2.65, 2.2, 1.9)
    box(ax, 4.2, 0.1, 4.8, 0.7, "Compare masks: mismatching pixels, agreement %, IoU, Dice\n(implementation agreement - NOT flood-detection accuracy)", "#d7f2ea", fs=8.5)
    arrow(ax, 9.8, 1.35, 8.6, 0.8); arrow(ax, 8.3, 3.95, 7.8, 0.8)
    box(ax, 0.2, 0.1, 3.8, 0.7, "Timers: CPU wall clock\nH2D, kernels, D2H: CUDA events\nend-to-end: host wall clock", "#efefef", fs=7.5)
    fig.savefig(OUT / "architecture.png", dpi=170, bbox_inches="tight"); plt.close(fig)

def decomposition():
    fig, ax = plt.subplots(figsize=(10, 5.4)); ax.set_xlim(0, 10); ax.set_ylim(0, 5.4); ax.axis("off")
    ax.text(5, 5.15, "Data decomposition: image -> 2-D grid of 2-D blocks -> one thread per pixel", ha="center", fontsize=12)
    # image grid 4x3 blocks
    x0, y0, bw, bh = 0.4, 0.9, 0.95, 0.95
    for r in range(3):
        for c in range(4):
            ax.add_patch(Rectangle((x0 + c * bw, y0 + (2 - r) * bh), bw, bh, fc="#cfe3fa" if (r + c) % 2 else "#e6f0fc", ec="#808080"))
            ax.text(x0 + c * bw + bw / 2, y0 + (2 - r) * bh + bh / 2, f"block\n({c},{r})", ha="center", va="center", fontsize=7)
    ax.add_patch(Rectangle((x0 + 3 * bw + 0.55, y0), 0.4, 3 * bh, fc="#f9d3c0", ec="none", alpha=0.7))
    ax.text(x0 + 2 * bw, y0 - 0.45, "grid = ceil(W/bx) x ceil(H/by)   (right/bottom blocks overhang: threads guard x<W, y<H)", ha="center", fontsize=8, color=INK2)
    ax.text(x0 + 2 * bw, y0 + 3 * bh + 0.15, "Image W x H pixels", ha="center", fontsize=9)
    # block zoom
    bx0, by0, s = 5.6, 1.2, 0.3
    for r in range(8):
        for c in range(8):
            ax.add_patch(Rectangle((bx0 + c * s, by0 + (7 - r) * s), s, s, fc="#fbe7c0" if r % 2 else "#fdf3dc", ec="#b0b0b0", lw=0.5))
    ax.text(bx0 + 4 * s, by0 + 8 * s + 0.12, "one block, e.g. 8x8 = 64 threads = 2 warps", ha="center", fontsize=9)
    ax.text(bx0 + 4 * s, by0 - 0.35, "pixel (x,y):  x = blockIdx.x*blockDim.x + threadIdx.x\n               y = blockIdx.y*blockDim.y + threadIdx.y", ha="center", fontsize=8, family="monospace")
    arrow(ax, x0 + 4 * bw + 0.1, y0 + 1.5 * bh, bx0 - 0.15, by0 + 4 * s)
    ax.text(8.6, 3.4, "warp = 32 consecutive\nthreadIdx.x values\n(row-major):\nblock 32x8 -> a warp\nreads one row segment;\nblock 8x8 -> a warp spans\n4 rows", fontsize=8, color=INK2, va="top")
    fig.savefig(OUT / "decomposition.png", dpi=170, bbox_inches="tight"); plt.close(fig)

def memory():
    fig, ax = plt.subplots(figsize=(10.5, 4.6)); ax.set_xlim(0, 10.5); ax.set_ylim(0, 4.6); ax.axis("off")
    ax.text(5.25, 4.35, "Memory strategy: 8 bytes of device memory per pixel, allocated once and reused", ha="center", fontsize=12)
    box(ax, 0.2, 2.2, 1.9, 1.5, "Host\ninput image\n(pageable, or\npinned staging)", "#e8e8e8", fs=8.5)
    box(ax, 0.2, 0.3, 1.9, 1.3, "Host outputs\nmask (N bytes)\nhighlight (3N)", "#e8e8e8", fs=8.5)
    bufs = [("dIn  3N\ninput BGR", 2.9, 2.7), ("dMaskA  N\nthreshold / final mask", 5.0, 2.7), ("dMaskB  N\nping-pong partner", 7.1, 2.7), ("dOut  3N\nhighlighted BGR", 5.0, 0.6)]
    for t, x, y in bufs: box(ax, x, y, 1.9, 1.1, t, "#fbe7c0", fs=8.5)
    arrow(ax, 2.1, 3.0, 2.9, 3.2); ax.text(2.2, 3.55, "H2D (3N)", fontsize=8, color=INK2)
    arrow(ax, 4.8, 3.25, 5.0, 3.25); arrow(ax, 6.9, 3.35, 7.1, 3.35); arrow(ax, 7.1, 3.05, 6.9, 3.05)
    ax.text(9.1, 2.35, "4 morphology kernels\nping-pong A<->B,\nfinal mask in A", fontsize=7.5, ha="center", color=INK2)
    arrow(ax, 5.95, 2.7, 5.95, 1.7); ax.text(6.05, 2.05, "highlight\nkernel", fontsize=7.5, color=INK2)
    arrow(ax, 5.0, 1.15, 2.1, 1.0); ax.text(3.2, 0.95, "D2H (N + 3N)", fontsize=8, color=INK2)
    ax.text(9.3, 1.3, "Legacy design: 11N bytes\n(5 mask buffers)\nThis design: 8N bytes\n12 MP image: 96 MB\nvs 132 MB", fontsize=8.5, color=INK2)
    fig.savefig(OUT / "memory_strategy.png", dpi=170, bbox_inches="tight"); plt.close(fig)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    architecture(); decomposition(); memory(); print("diagrams written to", OUT)
