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
rem Compile for the installed GPU, avoiding the compiler's old sm_52 default
rem and repeated driver JIT work. Set CUDA_ARCH explicitly for another target.
if not defined CUDA_ARCH set "CUDA_ARCH=native"
"%CUDA_PATH%\bin\nvcc.exe" -O3 --fmad=false --extended-lambda -std=c++17 -arch=%CUDA_ARCH% -shared -Xcompiler="/MD /O2" "%ROOT%..\..\+core\swe_field_cuda_precision_backend.cu" -o "%ROOT%+bin\swe_field_cuda_precision_backend.dll" > "%LOG%" 2>&1
if errorlevel 1 (
    type "%LOG%"
    exit /b 1
)
del /q "%ROOT%+bin\swe_field_cuda_precision_backend.exp" "%ROOT%+bin\swe_field_cuda_precision_backend.lib" 2>nul
del /q "%LOG%" 2>nul
echo Built %ROOT%+bin\swe_field_cuda_precision_backend.dll
