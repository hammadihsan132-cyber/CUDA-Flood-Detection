# PDC Flood Region Highlighting — VS Code Project

This project is designed to be opened and developed in Visual Studio Code.

## Core implementation
- CPU reference: C++17.
- GPU implementation: custom CUDA C++ kernels.
- Image loading and utilities: OpenCV C++.
- Optional performance graphs: Python, pandas and matplotlib.

Keeping both the CPU reference and CUDA implementation in C++ is the safest
way to satisfy the CCP's CPU-reference and CUDA C/C++ deliverables. Python is
used for supplementary analysis and visualization.

## Toolchain
- NVIDIA RTX 3050 Laptop GPU, compute capability 8.6.
- CUDA Toolkit 12.6.
- Visual Studio 2022 Build Tools, MSVC v143 x64/x86 (14.38).
- CMake 4.5.1 and NMake.
- OpenCV native package. The library filenames `opencv_world4110.lib` and
  `opencv_world4110.dll` indicate OpenCV 4.11.0.

## Open in VS Code
1. Extract this ZIP.
2. Open VS Code.
3. Select **File > Open Folder** and choose the extracted
   `CUDA_Flood_Detection_VSCode` folder.
4. Install the recommended C/C++, CMake Tools and Python extensions if prompted.

## OpenCV path
Your OpenCV package is configured at:

`D:/Download/opencv/build`

This directory contains `OpenCVConfig.cmake`. If you move OpenCV, update
`OpenCV_DIR` in `CMakePresets.json`.

## Configure and build in VS Code
1. Open **Terminal > New Terminal**.
2. Select a **Command Prompt** terminal profile (not PowerShell).
3. Initialize the MSVC environment:

```cmd
call "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\Common7\\Tools\\VsDevCmd.bat" -arch=x64
```

4. Configure and build:

```cmd
cmake --preset windows-nmake-cuda
cmake --build --preset release
```

This uses the NMake Makefiles generator. It avoids the missing Visual Studio
CUDA `.props` integration that caused the previous Visual Studio-generator
configuration to fail.

Expected executable:

`build-nmake\\flood_highlight.exe`

## Run
```cmd
build-nmake\\flood_highlight.exe dataset\\input_images\\sample.jpg
```

Optional resize to a target width:

```cmd
build-nmake\\flood_highlight.exe dataset\\input_images\\sample.jpg 1024
```

## Dataset
Download FloodNet from:
https://github.com/BinaLab/FloodNet-Supervised_v1.0

The dataset is not included in this ZIP. Follow the repository's download
instructions and license terms. Put test images in `dataset/input_images/`
and matching ground-truth masks in `dataset/ground_truth/`.

## Python analysis (optional)
Python is not required to compile or run the C++/CUDA application. It is used
to plot benchmark results.

```cmd
python -m venv .venv
.venv\\Scripts\\activate
python -m pip install -r requirements.txt
python tools\\plot_results.py
```

## Outputs
- `results/cpu_mask.png`
- `results/gpu_mask.png`
- `results/cpu_highlighted.png`
- `results/gpu_highlighted.png`
- `results/performance.csv`
- `results/graphs/` after running the plotting script.

## Algorithm and limitations
This starter uses HSV colour thresholds to identify candidate blue/cyan water
pixels, followed by morphological opening and closing and red highlighting.
It is a transparent image-processing baseline, not a trained AI model.
It may confuse water with blue roofs, shadows, pools and other surfaces, and
may miss muddy or grey floodwater. Tune thresholds on validation images and
document limitations.

CPU/GPU mask agreement measures implementation consistency, not flood
detection accuracy. For segmentation evaluation, compare predictions with the
correct FloodNet water-class ground-truth pixels after confirming the dataset
label encoding.

## Performance methodology
The executable reports CPU time, H2D transfer, CUDA kernel time, D2H
transfer, GPU end-to-end time, speedup, throughput and CPU/GPU mask
agreement. It uses five repetitions and reports medians.
