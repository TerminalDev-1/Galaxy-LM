@echo off
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
)
nvcc -std=c++17 -O2 -arch=sm_89 "%~dp0cuda\galaxy_ablation_relu2.cu" -o "%~dp0galaxy_ablation_relu2.exe"
if errorlevel 1 exit /b 1
"%~dp0galaxy_ablation_relu2.exe" %*
