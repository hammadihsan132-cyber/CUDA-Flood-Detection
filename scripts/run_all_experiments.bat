@echo off
rem Windows version of scripts/run_all_experiments.sh   Usage: scripts\run_all_experiments.bat [preset] [--quick]
setlocal
cd /d "%~dp0.."
set PRESET=%1
if "%PRESET%"=="" set PRESET=windows-nmake-cuda
set BIN=build\%PRESET%
if not exist %BIN%\flood_benchmark.exe (echo Build first: scripts\build.bat %PRESET% & exit /b 1)
if not exist results mkdir results
if not exist results\profiling mkdir results\profiling
echo == 1/6 tests
call scripts\run_tests.bat %PRESET% || (echo TESTS FAILED & exit /b 1)
echo == 2/6 hardware info
nvidia-smi -q > results\profiling\nvidia_smi_full.txt 2>&1
nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm,power.limit --format=csv > results\gpu_info.csv 2>&1
echo == 3/6 benchmark sweep
%BIN%\flood_benchmark.exe --pinned off,on %2 --out results\benchmark_results.csv --sysinfo results\system_info.json > results\benchmark_log.txt 2>&1
type results\benchmark_log.txt
echo == 4/6 demo runs
for %%f in (dataset\samples\*.png) do %BIN%\flood_highlight.exe %%f --out results\demo_runs\%%~nf --repeats 10 > results\demo_runs_%%~nf.log 2>&1
echo == 5/6 charts + verification
python tools\make_figures.py && python tools\verify_results.py || exit /b 1
echo == 6/6 report + slides
python tools\build_report.py && python tools\build_presentation.py
echo Done.
