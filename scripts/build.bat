@echo off
rem build.bat [JOBS] : builds the patched llama-server from src into build_full
call "%~dp0vcvars.bat" || exit /b 1
cd /d "%~dp0.."
set "PATH=%CD%\venv\Scripts;%PATH%"
set "JOBS=%~1"
if not defined JOBS set "JOBS=%NUMBER_OF_PROCESSORS%"
if not exist build_full\build.ninja cmake -S src -B build_full -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_NUMBER=13758 || exit /b 1
cmake --build build_full --target llama-server -j %JOBS%
