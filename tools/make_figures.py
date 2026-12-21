#!/usr/bin/env python3
"""Generate every chart of the report from the raw CSV files.

  python tools/make_figures.py                      # results/benchmark_results.csv + legacy data
  python tools/make_figures.py --bench X.csv --out DIR

Charts are produced ONLY from measured CSV rows. Rows flagged gpu_emulated=1 (host
emulation, not a GPU) are refused unless --allow-emulated is given, and then every
figure is stamped "EMULATED - not GPU data".
Each PNG has a sidecar results/graphs/figure_data/<name>.csv holding the plotted
numbers; tools/verify_results.py recomputes them independently from the raw CSV.
"""
import argparse, sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from common_plot import *

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG = dict(block="16x16", morph="global", pinned=0)   # reference configuration

def add_block(df):
    df["block"] = df.block_x.astype(str) + "x" + df.block_y.astype(str)
    return df

def default_rows(df):
    return df[(df.block == DEFAULT_CFG["block"]) & (df.morph == DEFAULT_CFG["morph"]) & (df.pinned == DEFAULT_CFG["pinned"])].sort_values("megapixels")

def stamp(fig, emulated):
    if emulated:
        fig.text(0.5, 0.5, "EMULATED - not GPU data", ha="center", va="center", fontsize=30, color="#999999", alpha=0.35, rotation=20)

def fig_time_breakdown(df, out, emu):
    d = default_rows(df)
    if d.empty: return
    cols = [("h2d_ms_median", "H2D transfer", BLUE), ("kernel_ms_median", "CUDA kernels", ORANGE), ("d2h_ms_median", "D2H transfer", AQUA)]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = range(len(d)); bottom = [0.0] * len(d)
    for col, label, color in cols:
        ax.bar(x, d[col], bottom=bottom, color=color, label=label, width=0.6, edgecolor="white", linewidth=2)
        bottom = [b + v for b, v in zip(bottom, d[col])]
    ax.set_xticks(list(x)); ax.set_xticklabels([f"{w}x{h}" for w, h in zip(d.width, d.height)], rotation=20)
    ax.set_ylabel("Median time per frame (ms)"); ax.set_title("GPU time breakdown by resolution (block 16x16, global-memory morphology, pageable memory)")
    ax.legend(loc="upper left"); stamp(fig, emu)
    save(fig, out, "gpu_time_breakdown", d[["width", "height", "h2d_ms_median", "kernel_ms_median", "d2h_ms_median"]])

def fig_cpu_vs_gpu(df, out, emu):
    d = default_rows(df)
    if d.empty: return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    series = [("cpu1_ms_median", "CPU, 1 thread", BLUE), ("cpuN_ms_median", "CPU, all threads (OpenMP)", ORANGE),
              ("total_ms_median", "GPU end-to-end", AQUA), ("kernel_ms_median", "GPU kernels only", YELLOW)]
    keep = ["megapixels"]
    for i, (c, l, col) in enumerate(series):
        if c == "cpuN_ms_median" and (d.cpuN_threads == 1).all(): continue
        ax.plot(d.megapixels, d[c], color=col, marker=MARKERS[i], label=l); keep.append(c)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Image size (megapixels, log)"); ax.set_ylabel("Median time (ms, log)")
    ax.set_title("Execution time versus image size"); ax.legend(); stamp(fig, emu)
    save(fig, out, "cpu_vs_gpu_time", d[keep])

def fig_speedup(df, out, emu):
    d = default_rows(df)
    if d.empty: return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(d.megapixels, d.speedup_kernel_vs_cpu1, color=YELLOW, marker="D", label="kernels only vs 1-thread CPU")
    ax.plot(d.megapixels, d.speedup_e2e_vs_cpu1, color=AQUA, marker="^", label="end-to-end vs 1-thread CPU")
    keep = ["megapixels", "speedup_kernel_vs_cpu1", "speedup_e2e_vs_cpu1"]
    if not (d.cpuN_threads == 1).all():
        ax.plot(d.megapixels, d.speedup_e2e_vs_cpuN, color=ORANGE, marker="s", label="end-to-end vs multi-thread CPU"); keep.append("speedup_e2e_vs_cpuN")
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle="--"); ax.text(d.megapixels.min(), 1.05, "break-even (1x)", color=INK2, fontsize=9)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Image size (megapixels, log)"); ax.set_ylabel("Speedup (x, log)")
    ax.set_title("Speedup of the CUDA pipeline"); ax.legend(); stamp(fig, emu)
    save(fig, out, "speedup_by_resolution", d[keep])

def fig_throughput(df, out, emu):
    d = default_rows(df)
    if d.empty: return
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ser = [("cpu1_mpix_s", "CPU, 1 thread", BLUE, "o"), ("gpu_e2e_mpix_s", "GPU end-to-end", AQUA, "^"), ("gpu_kernel_mpix_s", "GPU kernels only", YELLOW, "D")]
    keep = ["megapixels"]
    for c, l, col, m in ser: ax.plot(d.megapixels, d[c], color=col, marker=m, label=l); keep.append(c)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Image size (megapixels, log)"); ax.set_ylabel("Throughput (MPixels/s, log)")
    ax.set_title("Processing throughput"); ax.legend(); stamp(fig, emu)
    save(fig, out, "throughput_by_resolution", d[keep])

def fig_blocks(df, out, emu):
    d = df[(df.morph == "global") & (df.pinned == 0)]
    if d.block.nunique() < 2: return
    widths = sorted(d.width.unique()); blocks = sorted(d.block.unique(), key=lambda b: (int(b.split("x")[0]) * int(b.split("x")[1]), b))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    rows = []
    for ax, col, title in [(axes[0], "kernel_ms_median", "Kernel time"), (axes[1], "total_ms_median", "End-to-end time")]:
        n = len(blocks); bw = 0.8 / n
        for i, b in enumerate(blocks):
            vals = [float(d[(d.width == w) & (d.block == b)][col].iloc[0]) if not d[(d.width == w) & (d.block == b)].empty else float("nan") for w in widths]
            ax.bar([k + i * bw for k in range(len(widths))], vals, width=bw * 0.9, color=SERIES[i % 4], label=f"block {b}", edgecolor="white", linewidth=1)
            if col == "kernel_ms_median": rows += [dict(width=w, block=b, kernel_ms_median=v) for w, v in zip(widths, vals)]
        ax.set_xticks([k + bw * (n - 1) / 2 for k in range(len(widths))]); ax.set_xticklabels([str(w) for w in widths], rotation=20)
        ax.set_xlabel("Image width (px)"); ax.set_ylabel("Median time (ms)"); ax.set_title(title)
        ax.set_yscale("log")
    axes[0].legend(); stamp(fig, emu)
    fig.suptitle("Effect of CUDA block shape (global-memory morphology, pageable memory)", y=0.99)
    save(fig, out, "block_configuration_comparison", pd.DataFrame(rows))

def fig_morph(df, out, emu):
    d = df[(df.pinned == 0) & (df.block == DEFAULT_CFG["block"])]
    if d.morph.nunique() < 2: return
    d = d.sort_values("megapixels")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    rows = []
    for i, (m, col) in enumerate([("global", BLUE), ("shared", ORANGE)]):
        s = d[d.morph == m]; ax.plot(s.megapixels, s.morph_ms_median, color=col, marker=MARKERS[i], label=f"{m}-memory morphology")
        rows += [dict(megapixels=a, morph=m, morph_ms_median=b) for a, b in zip(s.megapixels, s.morph_ms_median)]
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Image size (megapixels, log)"); ax.set_ylabel("Morphology stage time (ms, log)")
    ax.set_title("Morphology kernels: global memory vs shared-memory tile (block 16x16)"); ax.legend(); stamp(fig, emu)
    save(fig, out, "morphology_global_vs_shared", pd.DataFrame(rows))

def fig_pinned(df, out, emu):
    d = df[(df.block == DEFAULT_CFG["block"]) & (df.morph == "global")]
    if d.pinned.nunique() < 2: return
    d = d.sort_values("megapixels")
    fig, ax = plt.subplots(figsize=(8, 4.6)); rows = []
    for i, (p, name, col) in enumerate([(0, "pageable", BLUE), (1, "pinned staging", ORANGE)]):
        s = d[d.pinned == p]; ax.plot(s.megapixels, s.total_ms_median, color=col, marker=MARKERS[i], label=f"{name}: end-to-end")
        ax.plot(s.megapixels, s.h2d_ms_median + s.d2h_ms_median, color=col, marker=MARKERS[i], linestyle="--", label=f"{name}: H2D+D2H copies only")
        rows += [dict(megapixels=a, pinned=p, total_ms_median=b, copies_ms=c + e) for a, b, c, e in zip(s.megapixels, s.total_ms_median, s.h2d_ms_median, s.d2h_ms_median)]
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Image size (megapixels, log)"); ax.set_ylabel("Median time (ms, log)")
    ax.set_title("Pageable vs pinned host staging"); ax.legend(); stamp(fig, emu)
    save(fig, out, "pinned_vs_pageable", pd.DataFrame(rows))

def fig_fractions(df, out, emu):
    d = default_rows(df)
    if d.empty: return
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(d.megapixels, 100 * d.kernel_fraction, color=ORANGE, marker="s", label="time in kernels")
    ax.plot(d.megapixels, 100 * d.transfer_fraction, color=BLUE, marker="o", label="time in H2D + D2H copies")
    ax.set_xscale("log"); ax.set_ylim(0, 100); ax.set_xlabel("Image size (megapixels, log)"); ax.set_ylabel("Share of GPU end-to-end time (%)")
    ax.set_title("Where the GPU end-to-end time goes"); ax.legend(); stamp(fig, emu)
    save(fig, out, "time_share_kernel_vs_transfer", d[["megapixels", "kernel_fraction", "transfer_fraction"]])

def fig_occupancy(df, out, emu):
    d = df[(df.pinned == 0) & (df.occupancy_threshold >= 0)]
    if d.empty: return
    d = d.drop_duplicates(["block", "morph"])
    fig, ax = plt.subplots(figsize=(8, 4.6)); labels = [f"{b}\n{m}" for b, m in zip(d.block, d.morph)]
    ax.bar(range(len(d)), 100 * d.occupancy_morph, color=BLUE, width=0.6, edgecolor="white", linewidth=2)
    ax.set_xticks(range(len(d))); ax.set_xticklabels(labels, fontsize=8); ax.set_ylim(0, 105)
    ax.set_ylabel("Theoretical occupancy of the morphology kernel (%)"); ax.set_title("Theoretical occupancy by block shape"); stamp(fig, emu)
    save(fig, out, "occupancy_by_block", d[["block", "morph", "occupancy_morph"]])

def fig_legacy(out):
    p = ROOT / "results" / "legacy" / "batch_25_final_summary.csv"
    if not p.exists(): return
    d = pd.read_csv(p); d["label"] = d.image.str.replace(".jpg", "", regex=False)
    d = d.sort_values(["width", "cpu_ms"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(range(len(d)), d.h2d_ms, color=BLUE, label="H2D", edgecolor="white", linewidth=1)
    ax.bar(range(len(d)), d.kernel_ms, bottom=d.h2d_ms, color=ORANGE, label="CUDA kernels", edgecolor="white", linewidth=1)
    ax.bar(range(len(d)), d.d2h_ms, bottom=d.h2d_ms + d.kernel_ms, color=AQUA, label="D2H", edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.label, rotation=90, fontsize=8)
    ax.set_ylabel("Mean time per frame (ms)"); ax.set_title("Legacy measurements (original implementation, 8x8 blocks, 25 FloodNet images): GPU time breakdown"); ax.legend()
    save(fig, out, "legacy_gpu_time_breakdown", d[["image", "width", "height", "h2d_ms", "kernel_ms", "d2h_ms"]])
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(range(len(d)), d.cpu_ms, color=BLUE, width=0.6, edgecolor="white", linewidth=1)
    ax.set_xticks(range(len(d))); ax.set_xticklabels(d.label, rotation=90, fontsize=8)
    ax.set_ylabel("CPU time (ms)"); ax.set_title("Legacy measurements: CPU time varies 3.3x between images of identical size (uncontrolled conditions)")
    save(fig, out, "legacy_cpu_time_variability", d[["image", "width", "height", "cpu_ms"]])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "results" / "benchmark_results.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "graphs"))
    ap.add_argument("--allow-emulated", action="store_true")
    a = ap.parse_args(); out = Path(a.out); style()
    fig_legacy(out)
    bp = Path(a.bench)
    if not bp.exists():
        print(f"NOTE: {bp} not found - only legacy charts generated. Run scripts/run_all_experiments first on a CUDA machine."); return 0
    df = pd.read_csv(bp)
    if df.empty: print("benchmark CSV is empty"); return 1
    emu = bool(df.gpu_emulated.max()) if "gpu_emulated" in df else False
    if emu and not a.allow_emulated:
        print("REFUSING: benchmark CSV was produced by the host emulation (gpu_emulated=1), not a GPU."); return 2
    df = add_block(df)
    for f in (fig_time_breakdown, fig_cpu_vs_gpu, fig_speedup, fig_throughput, fig_blocks, fig_morph, fig_pinned, fig_fractions, fig_occupancy):
        f(df, out, emu)
    print("figures written to", out); return 0

if __name__ == "__main__":
    sys.exit(main())
