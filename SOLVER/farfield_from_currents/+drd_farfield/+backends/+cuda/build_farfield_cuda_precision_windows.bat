@echo off
rem Compatibility alias: build only the active precision transport kernel.
call "%~dp0build_direct_transport_cuda_windows.bat"
exit /b %errorlevel%
