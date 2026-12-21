@echo off
rem Nsight profiling on Windows. Usage: scripts\profile_nsight.bat [preset] [image]
setlocal
cd /d "%~dp0.."
set PRESET=%1
if "%PRESET%"=="" set PRESET=windows-nmake-cuda
set IMG=%2
if "%IMG%"=="" set IMG=dataset\samples\synthetic_1600x1200.png
if not exist results\profiling mkdir results\profiling
where nsys >nul 2>nul && (nsys profile --stats=true --force-overwrite=true -o results\profiling\flood_nsys build\%PRESET%\flood_highlight.exe %IMG% --repeats 3 --warmup 1 --out results\profiling\run > results\profiling\nsys_stats.txt 2>&1) || echo nsys not installed - skipped
where ncu >nul 2>nul && (ncu --set full --launch-count 8 -o results\profiling\flood_ncu_global build\%PRESET%\flood_highlight.exe %IMG% --repeats 1 --warmup 0 --out results\profiling\run_g > results\profiling\ncu_global.txt 2>&1 & ncu --set full --launch-count 8 -o results\profiling\flood_ncu_shared build\%PRESET%\flood_highlight.exe %IMG% --repeats 1 --warmup 0 --morph shared --out results\profiling\run_s > results\profiling\ncu_shared.txt 2>&1) || echo ncu not installed - skipped
