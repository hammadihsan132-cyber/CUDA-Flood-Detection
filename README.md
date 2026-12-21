<div align="center">

# GPU-Accelerated Flood-Region Highlighting with CUDA

### A C++17 and NVIDIA CUDA project for parallel image processing, CPU–GPU validation, and reproducible performance analysis

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://en.cppreference.com/w/cpp/17)
[![CUDA](https://img.shields.io/badge/NVIDIA-CUDA-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![CMake](https://img.shields.io/badge/Build-CMake-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-0078D4?logo=windows&logoColor=white)]()
[![Focus](https://img.shields.io/badge/Focus-Parallel%20Computing-6f42c1)]()

**[Source Code](https://github.com/hammadihsan132-cyber/CUDA-Flood-Detection) · [Technical Report](docs/report/Technical_Report.md) · [Project Presentation](docs/presentation/CUDA_Flood_Detection_CCP.pptx)**

</div>

---

## Project Overview

GPU-Accelerated Flood-Region Highlighting with CUDA is a parallel-computing project that investigates how NVIDIA GPUs can accelerate image-processing operations used to identify and highlight **candidate flood-water regions** in aerial imagery.

The project implements a deterministic HSV colour-thresholding and morphological-processing pipeline in two independent versions:

- **CPU reference implementation:** a C++17 implementation that provides a baseline for output validation and performance comparison.
- **CUDA GPU implementation:** custom CUDA C++ kernels that distribute pixel-level processing across GPU threads.

Both implementations process the same input image and generate candidate-water masks and highlighted outputs. The application compares CPU and GPU results, while a separate benchmark executable measures processing performance under different image resolutions, CUDA block configurations, morphology implementations and host-memory modes.

The emphasis is not only on acceleration. The project also addresses correctness, memory transfers, kernel execution time, reproducibility, automated testing and transparent reporting.

> **Important scope and validation note**
>
> This project produces candidate water-region highlights using a colour-based image-processing rule. It is a research and engineering prototype intended for **human review**, not a certified flood-mapping, emergency-response or autonomous decision system.
>
> CPU/GPU agreement demonstrates implementation consistency; it does not establish flood-detection accuracy. The current HSV-based method has known limitations, particularly for muddy or low-saturation floodwater. Consult the technical report and validation evidence before interpreting results.

## Project at a Glance

| Area | Implementation |
|---|---|
| Core language | C++17 |
| GPU programming | NVIDIA CUDA C++ |
| Image-processing method | HSV thresholding and morphological operations |
| CPU baseline | Independent C++ reference pipeline |
| GPU processing | Custom CUDA kernels |
| Morphology variants | Global-memory and shared-memory implementations |
| Memory experiments | Pageable and pinned host memory |
| Benchmarking | Kernel, transfer and end-to-end measurements |
| Build system | CMake |
| Testing | CPU tests, CUDA tests, host-emulation logic tests and CLI checks |
| Analysis and reporting | Python, CSV, Matplotlib and generated reports |

## Key Features

- Independent CPU and CUDA implementations of the image-processing pipeline.
- HSV-based candidate-water pixel classification.
- Morphological opening and closing using a 3×3 neighbourhood.
- Red overlay generation for visual inspection of candidate regions.
- Configurable CUDA thread-block dimensions.
- Global-memory and shared-memory morphology variants.
- Pageable and pinned host-memory benchmark modes.
- Reusable GPU buffers and explicit CUDA resource management.
- Separate timing for host-to-device transfers, kernels and device-to-host transfers.
- End-to-end CPU and GPU performance comparison.
- CPU/GPU output-difference masks and correctness checks.
- Synthetic image generation for repeatable experiments.
- Benchmark sweeps, CSV outputs, performance graphs and system information.
- Build, test, experiment, profiling and report-generation scripts.
- Technical report, presentation, demo guide and viva preparation material.

## Processing Pipeline

The main application follows a sequence of image-processing stages.

```text
                 Input Aerial / Test Image
                            |
                            v
                   Image Loading (C++)
                            |
                 +----------+----------+
                 |                     |
                 v                     v
            CPU Pipeline          CUDA Pipeline
             (C++17)                (GPU)
                 |                     |
                 v                     v
          HSV Thresholding       HSV Threshold Kernel
                 |                     |
                 v                     v
          Morphological          Morphological
             Opening                Opening
                 |                     |
                 v                     v
          Morphological          Morphological
             Closing                Closing
                 |                     |
                 v                     v
          Red Highlighting       Red Highlight Kernel
                 |                     |
                 +----------+----------+
                            |
                            v
                   CPU / GPU Comparison
                            |
                            v
              Masks, Images, Metrics and Logs
                            |
                            v
                 Performance CSV / Reports
```

### 1. Image Input

The application loads an input image and prepares its pixel data for CPU and GPU processing. Synthetic samples are also provided for repeatable testing without requiring the original FloodNet dataset.

### 2. HSV Thresholding

Pixels are converted or interpreted in HSV colour space and classified using configured hue, saturation and value thresholds. Pixels satisfying the configured colour rule are marked as candidate water.

### 3. Morphological Opening

Opening applies erosion followed by dilation. It is used to reduce isolated candidate pixels and small noise regions.

### 4. Morphological Closing

Closing applies dilation followed by erosion. It is used to fill small gaps and holes within candidate regions.

### 5. Region Highlighting

Candidate pixels are highlighted with a red overlay, while non-candidate pixels retain the original image appearance. The output is intended to make candidate regions easier to inspect.

### 6. CPU–GPU Comparison

The CPU and GPU masks are compared to identify differences. The application can export a difference mask and comparison image alongside the individual outputs.

### 7. Measurement and Export

The application records processing measurements and saves output images and performance data for further analysis.

## CUDA Implementation and Optimization

A major objective of this project is to study how implementation choices affect GPU performance.

### CUDA Thread and Block Mapping

The image is processed using a two-dimensional CUDA grid. Threads are mapped to image coordinates, with boundary checks to handle image dimensions that are not exact multiples of the selected block dimensions.

The application supports the following block configurations:

| Block configuration | Threads per block |
|---|---:|
| `8×8` | 64 |
| `16×16` | 256 |
| `32×8` | 256 |

The benchmark allows different configurations to be evaluated rather than assuming that one block shape is optimal for every GPU and image size.

### Global-Memory Morphology

The global-memory implementation reads neighbourhood pixels from global memory while performing the morphological operations. It provides a reference implementation for comparing memory-access strategies.

### Shared-Memory Morphology

The shared-memory implementation cooperatively loads image tiles and the required halo region into CUDA shared memory. Threads then access neighbourhood data from the tile.

This approach is intended to reduce repeated global-memory accesses. Its actual performance depends on tile dimensions, synchronization overhead, occupancy and the GPU architecture.

### GPU Memory Management

The project includes reusable device buffers and ping-pong mask buffers for sequential processing stages. It also supports pageable and pinned host-memory modes for transfer experiments.

The benchmark considers the cost of memory transfers as well as kernel execution, helping distinguish kernel-level improvements from improvements in total application runtime.

### Performance Measurement

The measurement framework separates the following stages:

| Measurement | Description |
|---|---|
| H2D transfer | Host-to-device data transfer |
| Kernel time | CUDA processing time |
| D2H transfer | Device-to-host data transfer |
| GPU end-to-end time | Overall GPU processing path |
| CPU processing time | Reference CPU pipeline runtime |
| Throughput | Processed image data per unit of time |
| Speedup | CPU runtime divided by GPU runtime |

This distinction is important: a faster kernel does not necessarily result in a faster application if data-transfer and launch overheads dominate.

## Benchmarking and Experimental Evaluation

The project includes a dedicated benchmark executable, `flood_benchmark`, for evaluating different processing configurations.

### Experimental dimensions

- Input image resolutions.
- CUDA block configurations (`8×8`, `16×16`, `32×8`).
- Global-memory and shared-memory morphology.
- Pageable and pinned host memory.
- CPU and GPU processing time.
- Kernel, transfer and end-to-end runtime.
- Throughput and speedup.
- CPU/GPU output agreement.

### Benchmark outputs

The benchmark and analysis tools generate or use:

- `results/benchmark_results.csv`
- `results/system_info.json`
- `results/graphs/`
- `results/graphs/figure_data/`
- `results/benchmark_log.txt`
- `results/legacy_benchmark_audit.md`

The graph-generation and verification tools are designed to derive visualizations from machine-readable benchmark data. This makes the reported results easier to inspect and reproduce.

### Interpreting the available measurements

The repository distinguishes between **legacy measurements** and **new benchmark experiments**.

- **Legacy measurements:** original project runs on an NVIDIA RTX 3050 Laptop GPU, retained and re-analysed under `results/legacy/`. They are historical measurements, not newly collected results.
- **New benchmark sweep:** the benchmark framework supports controlled experiments across resolutions, block shapes, morphology variants and memory modes. Use the generated CSV and system-information files to identify which configurations were actually measured.
- **Host-emulation runs:** useful for checking CUDA-related logic on systems without an NVIDIA GPU, but they are not real GPU performance measurements.

Do not interpret emulated timings as CUDA hardware performance. Do not compare measurements from different machines without accounting for hardware, compiler, driver, build configuration and measurement methodology.

For the full methodology and the evidence available in this repository, see [`docs/report/Technical_Report.md`](docs/report/Technical_Report.md), [`docs/TEST_STATUS.md`](docs/TEST_STATUS.md) and the files under `results/`.

## Correctness, Testing and Validation

The project treats implementation correctness and flood-detection quality as separate evaluation questions.

### CPU/GPU Implementation Agreement

The CPU reference implementation is used to check the output of the CUDA implementation. The test and benchmark infrastructure includes checks for:

- Pixel classification and image-processing logic.
- Morphological operations.
- Image boundaries and dimensions.
- CPU/GPU output differences.
- Supported CUDA block configurations.
- Memory modes and processing paths.
- Invalid inputs and command-line arguments.
- CUDA error handling and resource management.

### Test Categories

| Test category | Purpose |
|---|---|
| CPU unit tests | Validate CPU processing and supporting utilities |
| CUDA tests | Exercise the real GPU implementation on a CUDA-capable machine |
| Emulated CUDA logic tests | Exercise supported CUDA logic without requiring a physical NVIDIA GPU |
| CLI smoke tests | Check application execution and input validation |
| Benchmark validation | Check benchmark outputs against the CPU reference |
| Syntax checks | Inspect CUDA source syntax using the documented frontend workflow |

The repository contains recorded test information in:

- [`docs/TEST_STATUS.md`](docs/TEST_STATUS.md)
- [`results/test_logs/`](results/test_logs/)
- [`tests/`](tests/)

**Always consult the current test logs and status report for the actual execution environment and test outcome.** A test that is skipped because no CUDA device is available must not be described as a successful real-GPU test.

### Detection Quality Is Not CPU/GPU Agreement

A matching CPU and GPU mask means the two implementations agree. It does not mean the mask correctly identifies all flooded areas.

The colour-based method can miss muddy, brown or grey water and can incorrectly highlight other blue or cyan objects. The project's existing validation material reports limited recall on the analysed FloodNet images. The detailed dataset, evaluation protocol, metrics and limitations are documented in the technical report and audit files.

For this reason, outputs should be treated as candidate regions for human inspection rather than definitive flood labels.

## Technology Stack

| Technology | Role |
|---|---|
| C++17 | Core application and CPU processing |
| NVIDIA CUDA C++ | GPU kernels and parallel processing |
| CMake | Cross-platform build configuration |
| MSVC / GCC | Supported host compiler options, subject to CUDA compatibility |
| `stb_image` | Image loading |
| `stb_image_write` | Image output |
| CTest | Test execution |
| Python | Experiment analysis and report generation |
| NumPy / pandas | Numerical and tabular analysis |
| Matplotlib | Performance visualizations |
| Nsight Systems / Nsight Compute | Optional GPU profiling |

OpenCV is not required by the current image I/O implementation. The project uses the bundled `stb` headers. OpenMP may be used automatically where supported by the compiler and build configuration.

## Requirements

For a real CUDA build, the documented project configuration requires:

| Requirement | Version / notes |
|---|---|
| NVIDIA GPU and driver | Default build targets compute capability 7.5 or later |
| CUDA Toolkit | 11.8 or later; host compiler must be supported by the selected CUDA release |
| CMake | 3.24 or later |
| C++17 compiler | MSVC 2019/2022 on Windows or GCC 9+ on Linux, subject to CUDA compatibility |
| Python | 3.9 or later for optional charts, reports and presentation generation |

For another GPU architecture, configure `CMAKE_CUDA_ARCHITECTURES` as appropriate. Check the installed CUDA Toolkit and the compiler compatibility guidance from NVIDIA before building.

A CUDA-capable NVIDIA GPU is required for real GPU execution and hardware performance measurements. A CPU-only configuration is available for CPU processing and supported emulated CUDA logic tests.

## Installation and Build

### 1. Clone the Repository

```bash
git clone https://github.com/hammadihsan132-cyber/CUDA-Flood-Detection.git
cd CUDA-Flood-Detection
```

### 2. Inspect Available CMake Presets

```bash
cmake --list-presets
```

The repository includes presets for the documented Windows CUDA, Linux CUDA and CPU-only workflows. Review `CMakePresets.json` if your compiler, CUDA Toolkit or GPU architecture differs from the documented setup.

### 3. Build on Linux / WSL with CUDA

```bash
scripts/build.sh linux-cuda
```

The project also provides a native-architecture option:

```bash
scripts/build.sh linux-cuda-native
```

Run these commands from a Linux or WSL shell with the required CUDA Toolkit and supported compiler installed.

### 4. Build on Windows with CUDA

Open an **x64 Native Tools Command Prompt for Visual Studio 2022**. Ensure that `nvcc` is available on `PATH`, then run:

```bat
scripts\build.bat windows-nmake-cuda
```

The documented Windows preset targets `sm_86` by default. Review `CMakePresets.json` and adjust the CUDA architecture for your GPU if required.

### 5. Build Without an NVIDIA GPU

For CPU reference processing and supported emulated CUDA logic tests:

```bash
scripts/build.sh cpu-only
```

This configuration does not provide real CUDA GPU execution or GPU performance measurements.

### 6. Build with Plain CMake

The equivalent CMake workflow is:

```bash
cmake --preset <preset-name>
cmake --build --preset <build-preset-name>
```

Use the exact preset names listed by `cmake --list-presets`. Build outputs are placed under the corresponding `build/<preset>/` directory.

## Running the Tests

The project provides platform-specific test scripts.

### Linux / WSL

```bash
scripts/run_tests.sh linux-cuda
```

### Windows

```bat
scripts\run_tests.bat windows-nmake-cuda
```

Test logs are saved under:

```text
results/test_logs/
```

On a CUDA-capable machine, the test workflow can run CPU tests, real CUDA tests, emulated CUDA logic tests and CLI smoke tests. If no compatible CUDA device is available, the real GPU test may be reported as skipped (exit code 77), depending on the test configuration.

For CPU-only testing, use the CPU-only build and the corresponding test configuration. Refer to `docs/TEST_STATUS.md` for the recorded test status.

## Running the Application

The main executable is `flood_highlight`.

A typical run on the included synthetic sample is:

```bash
build/linux-cuda/flood_highlight \
  dataset/samples/synthetic_1600x1200.png \
  --out results/run1
```

The Windows executable is located in the build directory produced by the selected Windows preset.

### Common command-line options

| Option | Purpose |
|---|---|
| `--out <directory>` | Output directory |
| `--block 8x8\|16x16\|32x8` | CUDA block configuration |
| `--morph global\|shared` | Select morphology implementation |
| `--pinned` | Enable pinned host-memory mode |
| `--repeats N` | Set the number of repetitions |
| `--cpu-threads N` | Configure CPU thread count |
| `--cpu-only` | Run the CPU reference path only |
| `--gt <path>` | Provide a matching FloodNet ground-truth mask for evaluation |
| `--synthetic WxH` | Generate a synthetic input of the requested dimensions |
| `--device N` | Select the CUDA device |

Check the executable's help output for the options supported by your particular build.

### Expected output files

A normal comparison run can produce:

| Output | Description |
|---|---|
| `input.png` | Input image |
| `cpu_mask.png` | Candidate-water mask from CPU processing |
| `gpu_mask.png` | Candidate-water mask from GPU processing |
| `cpu_highlighted.png` | CPU highlighted image |
| `gpu_highlighted.png` | GPU highlighted image |
| `diff_mask.png` | Difference between CPU and GPU masks; black indicates identical pixels |
| `comparison.png` | Combined visual comparison |
| `performance.csv` | Recorded performance measurements |

The application returns a non-zero status when the CPU and GPU results differ, as documented by the application interface.

## Reproducing Experiments, Charts and Documents

The experiment script automates the principal benchmark and reporting workflow.

### Linux / WSL

```bash
scripts/run_all_experiments.sh linux-cuda
```

For a shorter smoke run:

```bash
scripts/run_all_experiments.sh linux-cuda --quick
```

### Windows

```bat
scripts\run_all_experiments.bat windows-nmake-cuda
```

The workflow is designed to run the tests, capture hardware information, execute the benchmark sweep, generate demonstration outputs, create figures, verify result data, and rebuild the technical report and presentation.

The principal tools include:

| Tool | Responsibility |
|---|---|
| `tools/make_figures.py` | Generate performance figures |
| `tools/verify_results.py` | Verify result data and generated figures |
| `tools/build_report.py` | Generate the technical report |
| `tools/build_presentation.py` | Generate the project presentation |
| `tools/analyze_legacy_benchmark.py` | Analyse historical benchmark results |
| `scripts/profile_nsight.sh` | Optional Nsight profiling on supported Linux systems |
| `scripts/profile_nsight.bat` | Optional Nsight profiling on Windows |

A full experiment run should be performed on a CUDA-capable machine when real GPU measurements are required. Close unnecessary GPU-intensive applications, use a consistent power profile and retain the generated system information with the benchmark results.

### Manual Benchmark Example

```bash
build/linux-cuda/flood_benchmark \
  --widths 1024,4096 \
  --blocks 8x8,16x16,32x8 \
  --morph global,shared \
  --pinned off,on
```

The available options can be checked using the benchmark executable's help output.

## Dataset and Model Information

### FloodNet Dataset

The project references the [FloodNet dataset](https://github.com/BinaLab/FloodNet-Supervised_v1.0) for flood-image evaluation. The original dataset is not redistributed in this repository. Obtain it from the original source and follow the authors' access, attribution and licence requirements.

The repository includes synthetic samples for development and repeatable smoke testing:

- `dataset/samples/synthetic_640x480.png`
- `dataset/samples/synthetic_1600x1200.png`

Synthetic images are not a replacement for real aerial imagery and do not establish real-world detection accuracy.

### Model Artifacts

The `models/` directory contains model-related artifacts, including:

- U-Net checkpoint (`unet_floodnet_best.pth`).
- Logistic-regression model file.
- Model parameters and class-weight metadata.

The U-Net audit and evaluation are separate from the main CUDA HSV-thresholding pipeline. The presence of a trained model file does not mean that U-Net inference is part of the main CUDA application or that the CUDA benchmark measures deep-learning inference.

Refer to the model audit and technical report for the documented model evaluation and limitations.

## Repository Structure

```text
CUDA-Flood-Detection/
│
├── benchmarks/                 # Benchmark application
│   └── benchmark.cpp
│
├── dataset/
│   ├── samples/                 # Synthetic test images
│   └── README.md                # Dataset information
│
├── docs/
│   ├── demo/                    # Demo guide and evidence
│   ├── presentation/            # Slides and speaker script
│   ├── report/                  # Technical report and figures
│   ├── viva/                    # Viva preparation
│   ├── AUDIT_REPORT.md
│   ├── COMPLIANCE_MATRIX.md
│   └── TEST_STATUS.md
│
├── include/
│   └── flood/                   # Public C++ headers
│
├── models/                      # Model artifacts and metadata
│
├── results/
│   ├── demo_runs/               # Demo output
│   ├── graphs/                  # Plots and figure data
│   ├── legacy/                  # Historical experiment results
│   ├── profiling/               # Profiling information
│   └── test_logs/               # Test logs
│
├── scripts/                     # Build, test and experiment scripts
│
├── src/
│   ├── cpu_pipeline.cpp         # CPU reference implementation
│   ├── gpu_pipeline.cu          # CUDA implementation
│   ├── image_io.cpp             # Image input/output
│   ├── metrics.cpp              # Evaluation metrics
│   ├── synthetic.cpp            # Synthetic image generation
│   ├── system_info.cpp          # Hardware/system information
│   └── main.cpp                 # Main application
│
├── tests/
│   ├── emulation/               # Host CUDA emulation
│   └── syntax_check/            # CUDA syntax-check support
│
├── third_party/
│   └── stb/                     # Image I/O headers
│
├── tools/                       # Analysis, audit and report tools
│
├── CMakeLists.txt
├── CMakePresets.json
├── LICENSE_AND_ATTRIBUTION.md
├── requirements.txt
└── README.md
```

## Project Documentation

The repository includes supporting technical and assessment materials.

| Document | Description |
|---|---|
| [`docs/report/Technical_Report.docx`](docs/report/Technical_Report.docx) | Formatted technical report |
| [`docs/report/Technical_Report.md`](docs/report/Technical_Report.md) | Markdown version of the report |
| [`docs/presentation/CUDA_Flood_Detection_CCP.pptx`](docs/presentation/CUDA_Flood_Detection_CCP.pptx) | Project presentation |
| [`docs/presentation/SPEAKER_SCRIPT.md`](docs/presentation/SPEAKER_SCRIPT.md) | Presentation speaker notes |
| [`docs/demo/DEMO_GUIDE.md`](docs/demo/DEMO_GUIDE.md) | Demonstration instructions |
| [`docs/viva/VIVA_QA.md`](docs/viva/VIVA_QA.md) | Viva questions and answers |
| [`docs/AUDIT_REPORT.md`](docs/AUDIT_REPORT.md) | Repository audit and engineering changes |
| [`docs/COMPLIANCE_MATRIX.md`](docs/COMPLIANCE_MATRIX.md) | Requirements and evidence mapping |
| [`docs/TEST_STATUS.md`](docs/TEST_STATUS.md) | Recorded test execution status |
| [`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md) | Third-party attribution and licensing notes |

## Limitations and Responsible Use

The current implementation has several limitations:

- HSV thresholds are sensitive to lighting, shadows, image quality and colour balance.
- Muddy, brown, grey or low-saturation floodwater may not be detected.
- Blue roofs, pools, shadows and other blue/cyan objects may be incorrectly highlighted.
- CPU/GPU agreement does not establish semantic detection accuracy.
- Synthetic test images do not represent the full range of real flood conditions.
- GPU performance depends on the device, compiler, driver, image dimensions and configuration.
- Host-emulated CUDA tests cannot replace real-GPU testing or hardware benchmarking.

The application should be used as an experimental image-processing and screening tool. Its outputs require human interpretation and should not be used as the sole basis for emergency-response or safety-critical decisions.

## Future Improvements

Potential directions for further development include:

- Improving candidate-water segmentation for muddy and low-saturation floodwater.
- Evaluating alternative image-processing and segmentation methods against labelled datasets.
- Investigating a separately validated CUDA deep-learning inference pipeline.
- Extending experiments to additional NVIDIA GPU architectures.
- Exploring CUDA streams, asynchronous transfers and batched image processing.
- Improving benchmark automation and continuous integration.
- Expanding real-world validation across different geographic and environmental conditions.
- Publishing additional reproducibility information and machine-readable experiment summaries.

## Acknowledgements and Attribution

This project references the FloodNet dataset. Please consult the [original FloodNet repository](https://github.com/BinaLab/FloodNet-Supervised_v1.0) and associated publication for the appropriate dataset citation and licence conditions.

Third-party components and attribution details are provided in [`LICENSE_AND_ATTRIBUTION.md`](LICENSE_AND_ATTRIBUTION.md).

## Repository

**GitHub:** [hammadihsan132-cyber/CUDA-Flood-Detection](https://github.com/hammadihsan132-cyber/CUDA-Flood-Detection)

For questions, bug reports or technical discussion, please use the repository's GitHub Issues.

---

<div align="center">

**Engineering parallel solutions through correctness, performance measurement and reproducible experimentation.**

</div>
