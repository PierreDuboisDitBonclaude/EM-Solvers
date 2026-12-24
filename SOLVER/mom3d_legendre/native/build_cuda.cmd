@echo off
setlocal
if not defined VCToolsInstallDir (
 for /f "usebackq tokens=*" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%I\VC\Auxiliary\Build\vcvars64.bat"
)
pushd "%~dp0"
nvcc --use-local-env -O3 --shared --fmad=false -gencode arch=compute_75,code=compute_75 green_cuda.cu -o "..\mom3d_cuda.dll"
set rc=%errorlevel%
popd
exit /b %rc%
