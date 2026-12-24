@echo off
setlocal
if not defined CUDA_PATH exit /b 2
if not defined VSCMD_VER (
    for /f "usebackq delims=" %%V in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%V\Common7\Tools\VsDevCmd.bat" -arch=x64
)
cd /d "%~dp0"
set "TEMP=."
set "TMP=."
if not defined AXIAL_ARCH set "AXIAL_ARCH=sm_75"
set "FLAGS=--use-local-env -std=c++17 -O3 --fmad=false --shared -Xcompiler /O2 -arch=%AXIAL_ARCH%"
if not defined AXIAL_NVCC set "AXIAL_NVCC=%CUDA_PATH%\bin\nvcc.exe"
"%AXIAL_NVCC%" %FLAGS% -DAXIAL_GREEN -Dproject_axial=green_project_axial axial_cuda.cu -o "..\..\green_surface_transfer\green_contour_cuda.dll"
if errorlevel 1 exit /b 1
"%AXIAL_NVCC%" %FLAGS% -Dproject_axial=bessel_project_axial axial_cuda.cu -o "..\..\farfield_rotational_bessel\bessel_cuda.dll"
exit /b %errorlevel%
