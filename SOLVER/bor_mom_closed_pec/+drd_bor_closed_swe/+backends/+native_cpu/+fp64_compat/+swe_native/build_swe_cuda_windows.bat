@echo off
setlocal EnableDelayedExpansion
set "ROOT=%~dp0"
set "LOG=%ROOT%cuda_build.log"

if not defined CUDA_PATH (
    for /f "delims=" %%D in ('dir /b /ad /o-n "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*" 2^>nul') do if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\%%D"
)
if not exist "%CUDA_PATH%\bin\nvcc.exe" (
    echo CUDA compiler not found. Set CUDA_PATH to the installed CUDA toolkit. > "%LOG%"
    type "%LOG%"
    exit /b 1
)

if not defined VSCMD_VER (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq delims=" %%V in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSROOT=%%V"
        if defined VSROOT call "!VSROOT!\Common7\Tools\VsDevCmd.bat" -arch=x64 >nul
    )
)

if not exist "%ROOT%+bin" mkdir "%ROOT%+bin"
"%CUDA_PATH%\bin\nvcc.exe" --use-local-env -O3 --shared -Xcompiler /O2 -gencode=arch=compute_75,code=sm_75 "%ROOT%cuda\swe_cuda_backend.cu" -o "%ROOT%+bin\swe_cuda_backend.dll" > "%LOG%" 2>&1
if errorlevel 1 goto :failed
"%CUDA_PATH%\bin\nvcc.exe" --use-local-env -O3 --shared -Xcompiler /O2 -gencode=arch=compute_75,code=sm_75 "%ROOT%cuda\swe_cuda_current_ring_backend.cu" -o "%ROOT%+bin\swe_cuda_current_ring_backend.dll" >> "%LOG%" 2>&1
if errorlevel 1 goto :failed

echo SWE CUDA libraries built successfully.
exit /b 0

:failed
type "%LOG%"
exit /b 1
