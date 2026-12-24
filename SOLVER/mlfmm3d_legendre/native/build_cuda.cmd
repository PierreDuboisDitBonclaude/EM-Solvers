@echo off
setlocal
if not defined VCToolsInstallDir (
 for /f "usebackq tokens=*" %%I in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%I\VC\Auxiliary\Build\vcvars64.bat"
)
pushd "%~dp0"
if /I "%~1"=="wave" goto wave
if /I "%~1"=="warp-test" goto warp_test
if /I "%~1"=="cache" goto cache
nvcc --use-local-env -O3 --shared --fmad=false -gencode arch=compute_75,code=compute_75 group_cuda.cu -o "..\mlfmm3d_cuda.dll"
if errorlevel 1 goto done
:cache
nvcc --use-local-env -O3 --shared --fmad=false -gencode arch=compute_75,code=compute_75 cache_cuda.cu -o "..\mlfmm3d_cache_cuda.dll"
if errorlevel 1 goto done
if /I "%~1"=="cache" goto done
:wave
nvcc --use-local-env -O3 --shared --fmad=false -gencode arch=compute_75,code=compute_75 wave_gpu.cu -o "..\mlfmm3d_wave_cuda.dll"
goto done
:warp_test
if "%~2"=="" (popd & exit /b 2)
nvcc --use-local-env -O3 --shared --fmad=false -gencode arch=compute_75,code=compute_75 "..\..\..\tests\measure_mom_warp_candidate.cu" -o "%~f2"
:done
set rc=%errorlevel%
popd
exit /b %rc%
