@echo off
rem Run all tests and keep the log.  Usage: scripts\run_tests.bat [preset]
setlocal
cd /d "%~dp0.."
set PRESET=%1
if "%PRESET%"=="" set PRESET=windows-nmake-cuda
if not exist results\test_logs mkdir results\test_logs
(echo # preset=%PRESET% & nvidia-smi -L) > results\test_logs\ctest_%PRESET%_latest.txt 2>&1
ctest --preset %PRESET% --output-on-failure -V >> results\test_logs\ctest_%PRESET%_latest.txt 2>&1
type results\test_logs\ctest_%PRESET%_latest.txt
