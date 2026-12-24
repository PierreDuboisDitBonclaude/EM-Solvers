@echo off
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "SWE_CUDA=%ROOT%..\+swe_native\cuda"
if not exist "%SWE_CUDA%\swe_cuda_backend.cu" (
    echo Missing solver-local swe_native CUDA sources.
    exit /b 1
)
if not defined CUDA_PATH (
    for /f "delims=" %%D in ('dir /b /ad /o-n "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%D"
)
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo CUDA compiler not found. Set CUDA_PATH.
    exit /b 1
)
if not defined VSCMD_VER (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%V in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%V"
        if defined VSROOT call "!VSROOT!\Common7\Tools\VsDevCmd.bat" -arch=x64 >nul
    )
)
if not exist "%ROOT%+native\+bin" mkdir "%ROOT%+native\+bin"
for %%K in (catalog horizontal_band_optimized sparse_m) do (
    "%CUDA_PATH%\bin\nvcc.exe" --use-local-env -O3 --shared -Xcompiler /O2 -gencode=arch=compute_75,code=sm_75 -I"%SWE_CUDA%" "%ROOT%+native\cuda\swe_cuda_%%K_backend.cu" -o "%ROOT%+native\+bin\swe_cuda_%%K_backend.dll"
    if errorlevel 1 exit /b 1
)
exit /b 0
