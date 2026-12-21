"""Requirements-to-evidence matrix (CCP document -> where it is satisfied -> status).

Status is computed from the files that really exist: items that need measurements from an NVIDIA GPU
are marked PENDING until results/benchmark_results.csv (non-emulated) / a GPU test log exists.
"""
def rows(D):
    gpu_bench = D["bench"] is not None
    gpu_tests = D["tests"]["gpu"] is not None
    P = "PENDING - run on a CUDA machine"
    def st(ok, pending=P): return "Done" if ok else pending
    return [
        ("Problem definition, justification, assumptions, dataset description", "Report sections 2-3; `dataset/README.md`", "docs/report", st(True)),
        ("System architecture and CPU/GPU pipelines", "Report sections 4-5; Figure 1", "`tools/make_diagrams.py`", st(True)),
        ("CPU reference implementation (C++17)", "`src/cpu_pipeline.cpp`", "17 CPU tests executed: " + (D["tests"]["cpu_unit"] or "log not found"), st(D["tests"]["cpu_unit"] is not None, "Implemented; test log missing")),
        ("CUDA C/C++ implementation", "`src/gpu_pipeline.cu`", "Real-GPU tests: " + (D["tests"]["gpu"] or "not yet run"), st(gpu_tests, "Implemented; compiled/run on GPU = PENDING (legacy version ran on RTX 3050)")),
        ("CUDA kernels: threshold, morphology (2 variants), highlight", "Report section 6", "Emulated logic tests: " + (D["tests"]["emulated"] or "log not found"), "Done (logic); GPU run PENDING" if not gpu_tests else "Done"),
        ("Thread/block/grid configuration and memory strategy documented", "Report sections 7-8; Figures 2-3", "`GpuOptions`, `--block`", st(True)),
        ("Correctness validation vs CPU reference on representative inputs", "Report section 9; `tests/test_gpu.cpp`", "Exhaustive colour test; 72 size x block x kernel combinations", "Done (emulated); real GPU PENDING" if not gpu_tests else "Done"),
        ("Performance: CPU time, GPU kernel time, end-to-end time, speedup, throughput, multiple sizes", "`flood_benchmark` -> `results/benchmark_results.csv`", "Legacy real-GPU data (2 resolutions) analysed", st(gpu_bench)),
        ("Experiments: block/grid configuration (8x8, 16x16, 32x8), data size, transfer overhead", "`flood_benchmark` sweep; report sections 7, 10", "`results/benchmark_results.csv`", st(gpu_bench)),
        ("Profiling with Nsight / timing tools, bottleneck interpretation", "`scripts/profile_nsight.*`; CUDA events", "Timing-based bottleneck analysis from legacy data done; Nsight reports: " + ("see results/profiling" if (D["sysinfo"] and gpu_bench) else "not available in the authoring environment (no NVIDIA GPU)"), "Timing: Done; Nsight: PENDING"),
        ("Source, build/run instructions, dataset references, evidence of execution", "`README.md`, `CMakePresets.json`, `docs/demo/evidence/`", "CPU/emulated run outputs; GPU screenshots to be added", "Done; GPU screenshots PENDING" if not gpu_bench else "Done"),
        ("Technical report (design, implementation, experiments, results, limitations, ethics)", "`docs/report/Technical_Report.docx`", "Generated from CSVs by `tools/build_report.py`", st(True)),
        ("Live demonstration and presentation", "`docs/presentation/`, `docs/demo/DEMO_GUIDE.md`, `docs/viva/`", "Slides, speaker script, viva Q&A", st(True)),
        ("Handle invalid inputs and CUDA runtime errors", "`validateColorView`, `GpuError`, `FLOOD_CUDA_CHECK`", "Unit tests incl. fault injection", st(True)),
        ("Cite datasets / external code, licences, privacy, limitations", "`LICENSE_AND_ATTRIBUTION.md`, report section 12", "-", st(True)),
        ("Audit of existing U-Net kept separate from CUDA benchmark", "Report section 11; `results/unet_audit.*`", "mIoU recomputed from the confusion matrix", st(D["unet"] is not None)),
        ("WP1 conflicting requirements / WP2 depth of analysis", "Report sections 2, 5-8, 13", "Trade-off discussion (accuracy, memory, transfer, maintainability)", st(True)),
        ("WP3-WP4 depth of knowledge / infrequent issues: coalescing, divergence, launch overhead, transfers, resource limits", "Report sections 6-8, 10", "Kernels + experiments", "Done (analysis); measured part " + ("Done" if gpu_bench else "PENDING")),
        ("WP5 suitability of implementation/hardware for the scenario", "Report sections 10, 13", "Break-even and transfer analysis", st(True)),
        ("WP7 consequences / human reviewer in the loop", "Report section 12", "-", st(True)),
        ("WP8 interdependence of components", "Report section 4", "Single pipeline, integrated tests", st(True)),
    ]

def as_markdown(D):
    r = rows(D)
    out = ["| CCP requirement | Where | Evidence | Status |", "|---|---|---|---|"]
    out += [f"| {a} | {b} | {c} | **{d}** |" for a, b, c, d in r]
    return "\n".join(out)
