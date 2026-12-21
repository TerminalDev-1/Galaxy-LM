@echo off
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
)
nvcc -std=c++17 -O2 -arch=sm_89 -I"%~dp0include" -I"%~dp0cuda" "%~dp0cuda\galaxy_kernels.cu" "%~dp0cuda\galaxy_train.cu" -o "%~dp0galaxy_train.exe"
if errorlevel 1 exit /b 1
"%~dp0galaxy_train.exe" %*
