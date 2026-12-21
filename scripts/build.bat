@echo off
rem Configure + build on Windows. Run from "x64 Native Tools Command Prompt for VS 2022"
rem (so cl.exe is on PATH) with the CUDA Toolkit installed (nvcc on PATH).
rem Usage: scripts\build.bat [preset]   default: windows-nmake-cuda
setlocal
cd /d "%~dp0.."
set PRESET=%1
if "%PRESET%"=="" set PRESET=windows-nmake-cuda
cmake --preset %PRESET% || exit /b 1
cmake --build --preset %PRESET% || exit /b 1
echo Built in build\%PRESET%
