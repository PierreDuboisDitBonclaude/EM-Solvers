@echo off
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
if not defined CUDA_PATH (
    for /f "delims=" %%D in ('dir /b /ad /o-n "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%D"
)
if not exist "%CUDA_PATH%\bin\nvcc.exe" exit /b 1
if not defined VSCMD_VER (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%V in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%V"
        if defined VSROOT call "!VSROOT!\Common7\Tools\VsDevCmd.bat" -arch=x64 >nul
    )
)
if not exist "%ROOT%+bin" mkdir "%ROOT%+bin"
"%CUDA_PATH%\bin\nvcc.exe" --use-local-env -std=c++17 -O3 --fmad=false --shared -Xcompiler /O2 -gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_75,code=compute_75 "%ROOT%ptd_transport_cuda.cu" -o "%ROOT%+bin\ptd_transport_cuda.dll"
exit /b %errorlevel%
