@echo off
rem Builds fmt_time.exe (times one matrix multiplication per quant format). Run setup.bat first.
call "%~dp0..\scripts\vcvars.bat" || exit /b 1
cd /d "%~dp0.."
cl /nologo /O2 /EHsc /std:c++17 /DGGML_SHARED /DGGML_BACKEND_SHARED /I src\ggml\include tools\fmt_time.cpp /Fo:build_full\fmt_time.obj /Fe:bin\dev\fmt_time.exe build_full\ggml\src\ggml.lib build_full\ggml\src\ggml-base.lib
