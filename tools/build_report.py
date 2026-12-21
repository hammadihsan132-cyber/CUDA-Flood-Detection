#!/usr/bin/env python3
"""Builds docs/report/Technical_Report.md and .docx from report_template.md and the result files.

  python tools/build_report.py

Every number is read from results/ at build time. If a measurement does not exist (for example the new
GPU benchmark on a machine without a GPU) the report says so explicitly instead of showing a value.
"""
import json, re, glob
from pathlib import Path
import pandas as pd
import report_data, compliance, docgen

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs" / "report"

def delatex(s):
    s = s.replace("$$", "").replace("\\;", " ")
    def inner(m):
        t = m.group(1)
        for a, b in [("\\le", "<="), ("\\ge", ">="), ("^\\circ", " deg"), ("\\times", "x"), ("\\max", "max"), ("\\min", "min"), ("\\,", " ")]:
            t = t.replace(a, b)
        return re.sub(r"[{}]", "", t)
    return re.sub(r"\$([^$\n]+)\$", inner, s)

NOTICE = ("> **{title}** The new benchmark sweep (resolution x block shape x morphology kernel x pageable/pinned) has not been run on an NVIDIA GPU in the environment "
          "where this package was prepared (no NVIDIA GPU, no nvcc). No GPU timing is therefore reported for it here and none has been estimated. "
          "Run `scripts/run_all_experiments.sh` (or `.bat`) on the target CUDA machine; it writes `results/benchmark_results.csv`, regenerates the charts, "
          "verifies them against the CSV and rebuilds this report with the measured numbers.")

def f(x, n=1): return f"{x:.{n}f}"

def hardware(D):
    rows = ["| Item | Original project measurements (real GPU) | New benchmark run |", "|---|---|---|"]
    s = D["sysinfo"]
    if D["bench"] is not None and s:
        gpu = f"{s.get('gpu_name')} (CC {s.get('gpu_compute_capability')}, {s.get('gpu_sm_count')} SMs, {s.get('gpu_cuda_cores')} CUDA cores, {s.get('gpu_total_memory_mib')} MiB)"
        new = {"GPU": gpu, "CUDA runtime / driver": f"{s.get('cuda_runtime_version')} / {s.get('cuda_driver_version')} (encoded as 1000*major+10*minor)",
               "CPU": f"{s.get('cpu_model')} ({s.get('cpu_logical_cores')} logical cores, OpenMP {'on' if s.get('openmp_enabled') else 'off'}, {s.get('cpu_multithread_baseline_threads')} threads for the parallel baseline)",
               "OS / compiler": f"{s.get('os')} / {s.get('host_compiler')} ({s.get('build_type')})", "Empty-kernel launch": f"{f(s.get('empty_kernel_launch_us', 0), 2)} us",
               "Input": s.get("input_source")}
    else:
        new = {k: "not yet measured (see notice)" for k in ["GPU", "CUDA runtime / driver", "CPU", "OS / compiler", "Empty-kernel launch", "Input"]}
    old = {"GPU": "NVIDIA GeForce RTX 3050 Laptop GPU, compute capability 8.6 (original README)", "CUDA runtime / driver": "CUDA Toolkit 12.6 (driver version not recorded)",
           "CPU": "not recorded in the repository", "OS / compiler": "Windows, MSVC v143 14.38, CMake 4.5.1, NMake (original README)", "Empty-kernel launch": "not measured",
           "Input": "25 FloodNet images (4000x3000, 4592x3072) + 2 single runs"}
    for k in old: rows.append(f"| {k} | {old[k]} | {new[k]} |")
    rows.append("")
    rows.append("The environment in which this package was prepared (Apple M5, macOS, Apple clang 21, no NVIDIA GPU) was used **only** for the CPU unit tests, the host-emulation logic tests and the CLI smoke tests; none of its timings are used as GPU evidence.")
    return "\n".join(rows)

def test_status(D):
    t = D["tests"]; line = lambda ok, name: f"{'EXECUTED - passed' if ok else 'NOT executed'}" + (f" (`{ok}`)" if ok else "")
    rows = ["| Test group | Status | Evidence |", "|---|---|---|",
            f"| CPU reference + utilities (17 tests, C++17) | {'EXECUTED - passed' if t['cpu_unit'] else 'not executed'} | {t['cpu_unit'] or '-'} |",
            f"| CUDA logic on the host emulation (16 tests: every size x block x kernel, all colours, halo, faults, leaks) | {'EXECUTED - passed' if t['emulated'] else 'not executed'} | {t['emulated'] or '-'} |",
            f"| Real CUDA tests on an NVIDIA GPU (`gpu_tests`, `gpu_cli_smoke`) | {'EXECUTED - passed' if t['gpu'] else '**NOT EXECUTED** (no GPU/nvcc where the package was prepared)'} | {t['gpu'] or 'run `scripts/run_tests.sh` on a CUDA machine'} |",
            "| `nvcc` compilation of `gpu_pipeline.cu` | " + ("see GPU log" if t["gpu"] else "**NOT EXECUTED**; clang's CUDA frontend parsed host and device code without diagnostics (`tests/syntax_check/`)") + " | - |"]
    return "\n".join(rows)

def block_results(T):
    if T is None: return NOTICE.format(title="Block-shape experiment: not yet measured.")
    s = "**Measured block-shape results** (largest image, global-memory morphology, pageable memory):\n\n" + T["blocks"] + "\n"
    if "block_best" in T:
        b, bm, w, wm, pct = T["block_best"]
        s += f"\nBest kernel time: **{b}** ({bm:.3f} ms); worst: {w} ({wm:.3f} ms); spread {pct:.1f} %. Compare with the occupancy columns and the hypothesis above; differences smaller than the standard deviation are not significant.\n"
    return s

def bench_results(D, T):
    if T is None: return NOTICE.format(title="### 10.2.2 New benchmark - NOT YET MEASURED.")
    big, small = T["largest"], T["smallest"]
    s = ["### 10.2.2 New benchmark (this implementation)", "",
         f"{T['configs']} configurations, all verified against the CPU reference; total mismatches over all configurations: **{T['mismatch_total']}**.", "",
         "Reference configuration: block 16x16, global-memory morphology, pageable host memory. Medians of the repeated trials.", "", T["resolution"], "",
         "![Figure 5. Execution time versus image size.](../../results/graphs/cpu_vs_gpu_time.png)", "",
         "![Figure 6. GPU time breakdown.](../../results/graphs/gpu_time_breakdown.png)", "",
         "![Figure 7. Speedup.](../../results/graphs/speedup_by_resolution.png)", "",
         "![Figure 8. Throughput.](../../results/graphs/throughput_by_resolution.png)", "",
         "![Figure 9. Share of end-to-end time in kernels vs transfers.](../../results/graphs/time_share_kernel_vs_transfer.png)", ""]
    s.append(f"**Reading the results.** At {int(big.width)}x{int(big.height)} the GPU end-to-end speedup over one CPU thread is {big.speedup_e2e_vs_cpu1:.1f}x (kernels alone: {big.speedup_kernel_vs_cpu1:.1f}x); kernels are {T['kernel_fraction_big']:.0f} % of the end-to-end time and the two copies {T['transfer_fraction_big']:.0f} %. "
             f"At {int(small.width)}x{int(small.height)} the end-to-end speedup is {small.speedup_e2e_vs_cpu1:.2f}x. "
             + (f"The end-to-end break-even point (speedup >= 1) is reached at width {T['breakeven']} px. " if T["breakeven"] else "The GPU end-to-end time never beat the single-thread CPU in this sweep. ")
             + ("The multi-threaded CPU baseline reduces the end-to-end advantage to " + f"{big.speedup_e2e_vs_cpuN:.1f}x at the largest size." if big.cpuN_threads > 1 else "No multi-threaded CPU baseline was available (no OpenMP)."))
    if T["morph"]:
        s += ["", "### 10.2.3 Global vs shared-memory morphology", "", T["morph"], "",
              f"The four morphology passes take {T['morph_ratio']:.2f}x as long with global memory as with the shared tile (values above 1 favour the tile). The tile reduces global reads per pixel from 9 to about 1 but adds a barrier and halo loads; on a GPU with a large L1/L2 cache the benefit can be small, which is why both variants are kept and measured.", "",
              "![Figure 10. Morphology kernels, global vs shared.](../../results/graphs/morphology_global_vs_shared.png)"]
    if T["pinned"]:
        s += ["", "### 10.2.4 Pageable vs pinned host memory", "", T["pinned"], "",
              "Pinned staging speeds up the DMA but adds one host `memcpy` in each direction; the table shows whether that trade pays off on this machine.", "",
              "![Figure 11. Pageable vs pinned.](../../results/graphs/pinned_vs_pageable.png)"]
    if (ROOT / "results" / "graphs" / "block_configuration_comparison.png").exists():
        s += ["", "![Figure 12. Block configuration comparison.](../../results/graphs/block_configuration_comparison.png)"]
    prof = ROOT / "results" / "profiling"
    s += ["", "### 10.2.5 Profiling", "", ("Nsight outputs are in `results/profiling/` (see `scripts/profile_nsight.*`)." if prof.exists() and any(prof.glob("*.nsys-rep")) or prof.exists() and any(prof.glob("*.ncu-rep"))
          else "Nsight Systems / Nsight Compute reports were **not available** for this report; bottleneck analysis is based on CUDA-event timing and the derived bandwidth/occupancy columns. `scripts/profile_nsight.sh` produces the reports on a machine with the tools installed.")]
    return "\n".join(s)

def unet_section(D):
    u = D["unet"]
    if not u: return "U-Net audit data not found."
    cm = pd.read_csv(ROOT / "results" / "legacy" / "unet_confusion_matrix.csv", index_col=0)
    names = [c["name"] for c in u["classes"]]
    w = cm.iloc[5].to_numpy(dtype=float); order = w.argsort()[::-1][:3]
    water_conf = ", ".join(f"{names[i]} {100 * w[i] / w.sum():.0f} %" for i in order)
    t = ["| id | class | GT pixels | IoU | precision | recall |", "|---|---|---|---|---|---|"]
    for c in u["classes"]:
        prec = "n/a" if c["precision"] is None else format(c["precision"], ".3f")
        t.append(f"| {c['id']} | {c['name']} | {c['gt_pixels']:,} | {c['iou']:.3f} | {prec} | {c['recall']:.3f} |")
    tr = u["training"]
    return "\n".join([
        f"**Scope.** The U-Net (PyTorch, `tools/train_unet.py`) is a *separate, earlier experiment* of the original project. It has **not** been accelerated, re-implemented or timed with the CUDA code of this project, and no U-Net timing appears in any benchmark here. PyTorch itself uses cuDNN on the GPU for training, but that is not part of this CCP's CUDA implementation.", "",
        f"- **Dataset and labels:** FloodNet supervised, 10 classes (Section 3); {u['validation_images']} validation images, {u['validation_pixels']:,} pixels.",
        f"- **Architecture:** {u['architecture']}.",
        f"- **Training:** {u['training_setup']}.",
        f"- **Per-epoch history:** {tr['epochs_logged']} epochs logged; best epoch {tr['best_epoch']} (validation mIoU on a 20-image subset {tr['best_val_miou_during_training']:.3f}); final training loss {tr['final_train_loss']:.3f}. {tr['note']}.",
        f"- **Checkpoint:** `{u['checkpoint']['file']}`, {u['checkpoint']['bytes']:,} bytes, SHA-256 `{u['checkpoint']['sha256']}` (selected by best validation mIoU).", "",
        f"**Full-validation result (recomputed from the stored confusion matrix, matches the stored report to {u['max_abs_iou_difference_vs_stored']:.0e}):** mIoU = **{u['miou_recomputed']:.4f}**, pixel accuracy {100*u['pixel_accuracy']:.1f} %.", "", "\n".join(t), "",
        f"The full 10x10 confusion matrix is in `results/legacy/unet_confusion_matrix.csv`. Water pixels (class 5) are predicted as: {water_conf}.", "",
        f"**Model limitations.** Classes never predicted: {', '.join(u['classes_never_predicted'])}; flooded-building recall is 0.1 %; water IoU is only {u['classes'][5]['iou']:.2f}. With 10 epochs, batch 2 and strong class imbalance (grass about 55 % of pixels) the model is under-trained and cannot support flood claims. It is documented for completeness and as a baseline for future work; no decision in this project depends on it."])

def main():
    D = report_data.load(); T = report_data.bench_tables(D)
    tpl = (REPORT / "report_template.md").read_text()
    lo = lambda x: f"{x:.0f}"
    cpu_lo, cpu_hi = D["legacy_cpu_ms_min"] / 1000, D["legacy_cpu_ms_max"] / 1000
    m = re.search(r"disagreements = (\d+) \(([\d.]+) %\)", "\n".join(Path(p).read_text(errors="ignore") for p in glob.glob(str(ROOT / "results" / "test_logs" / "*.txt"))))
    launch = "On the machine that produced the new benchmark the empty-kernel launch cost was " + f"{D['sysinfo']['empty_kernel_launch_us']:.2f} us per launch." if (D["bench"] is not None and D["sysinfo"] and "empty_kernel_launch_us" in D["sysinfo"]) else "The per-launch cost has not been measured yet (it is recorded in `results/system_info.json` by `flood_benchmark`)."
    u = D["unet"]
    vals = {
        "L_CPU_TYPICAL": f"{cpu_lo:.1f}-{cpu_hi:.1f} s", "LEGACY_IMAGES": str(D["legacy_images"]), "L_SPEEDUP_MIN": lo(D["legacy_speedup_min"]), "L_SPEEDUP_MAX": lo(D["legacy_speedup_max"]),
        "L_KERNEL_SHARE": lo(D["legacy_kernel_share"]), "L_KERNEL_MS": f(D["legacy_kernel_ms"], 1), "L_E2E_MS": f(D["legacy_e2e_ms"], 1), "L_TRANSFER_SHARE": lo(D["legacy_transfer_share"]), "L_D2H_SHARE": lo(D["legacy_d2h_share"]),
        "L_H2D_GBS": f"{D['legacy_h2d_gbs'][0]:.1f}-{D['legacy_h2d_gbs'][1]:.1f}", "L_D2H_GBS": f"{D['legacy_d2h_gbs'][0]:.1f}-{D['legacy_d2h_gbs'][1]:.1f}",
        "L_AMDAHL": f"{D['legacy_amdahl'][0]:.0f}x-{D['legacy_amdahl'][1]:.0f}x", "L_EFF_KERNEL_GBS": f"{D['legacy_eff_kernel_gbs'][0]:.0f}-{D['legacy_eff_kernel_gbs'][1]:.0f}",
        "L_CPU_SPREAD": f(D["legacy_cpu_spread"], 1), "L_CPU_MIN": lo(D["legacy_cpu_ms_min"]), "L_CPU_MAX": lo(D["legacy_cpu_ms_max"]), "L_D2H_MIN": lo(D["legacy_d2h_min"]), "L_D2H_MAX": lo(D["legacy_d2h_max"]),
        "RULE_PREC_MIN": lo(D["rule_prec_min"]), "RULE_PREC_MAX": lo(D["rule_prec_max"]), "RULE_PREC_N": str(D["rule_prec_n"]), "RULE_RECALL_MEAN": lo(D["rule_recall_mean"]), "RULE_RECALL_MIN": lo(D["rule_recall_min"]),
        "RULE_RECALL_MAX": lo(D["rule_recall_max"]), "RULE_ZERO": str(D["rule_zero_hit_images"]), "RULE_IMAGES": str(D["rule_images"]),
        "UNET_MIOU": f"{u['miou_recomputed']:.3f}" if u else "n/a", "LAUNCH_SENTENCE": launch,
        "FLOAT_DISAGREE": f"{int(m.group(1)):,} ({m.group(2)} %)" if m else "(value recorded in the CPU test log; log not found)",
        "ABSTRACT_NEW": ("**New GPU measurements** of this implementation over a resolution x block-shape sweep are reported in Section 10." if T else "**New GPU measurements** of this implementation (resolution x block-shape x kernel-variant x pinned sweep) require a CUDA machine and are **not yet included**; the harness and one-command procedure are provided, and this report regenerates itself from the resulting CSV."),
        "HARDWARE_TABLE": hardware(D), "METHOD_GPU": (f"{int(D['bench'].warmup.iloc[0])} untimed warm-up passes, then {int(D['bench'].repeats.iloc[0])} timed repetitions; CPU: 1 warm-up and {int(json.loads((ROOT/'results'/'system_info.json').read_text()).get('cpu_repeats', 5))} timed repetitions per resolution" if T else "warm-up passes followed by repeated timed passes (defaults: 5 warm-up, 30 timed; CPU 1 warm-up, 5 timed)"),
        "LEGACY_TABLE": D["legacy_table"], "BENCH_RESULTS": bench_results(D, T), "BLOCK_RESULTS": block_results(T), "TEST_STATUS": "**Test execution status (honest account):**\n\n" + test_status(D),
        "UNET_SECTION": unet_section(D), "COMPLIANCE_TABLE": compliance.as_markdown(D),
    }
    md = tpl
    for k, v in vals.items(): md = md.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{[A-Z_]+\}\}", md)
    if left: raise SystemExit(f"unresolved placeholders: {left}")
    md = delatex(md)
    (REPORT / "Technical_Report.md").write_text(md)
    (ROOT / "docs" / "COMPLIANCE_MATRIX.md").write_text("# Requirements-to-evidence compliance matrix\n\nGenerated by `tools/build_report.py`; status changes automatically when measurement files/logs appear.\n\n" + compliance.as_markdown(D) + "\n")
    (ROOT / "docs" / "TEST_STATUS.md").write_text("# Test execution status\n\nGenerated by `tools/build_report.py` from `results/test_logs/`.\n\n" + test_status(D) + "\n\nLogs found: " + (", ".join(D["tests"]["logs"]) or "none") + "\n")
    docgen.convert(md, REPORT / "Technical_Report.docx", REPORT,
                   "Design and Implementation of a GPU-Accelerated Intelligent Image Processing System Using CUDA",
                   "Flood-region highlighting for rapid disaster-response screening\nCOMP-460 Parallel and Distributed Computing - Complex Computing Problem - PAF-IAST\n[Team member names and student IDs - fill in before submission]")
    print("wrote", REPORT / "Technical_Report.docx", "| new GPU benchmark included:", T is not None, "| warnings:", D["warnings"])

if __name__ == "__main__":
    main()
