@echo off
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
)
nvcc -std=c++17 -O2 -arch=sm_89 -IC:\Galaxy-LM\include -IC:\Galaxy-LM\cuda C:\Galaxy-LM\cuda\galaxy_kernels.cu C:\Galaxy-LM\cuda\test_gpu_qa.cu C:\Galaxy-LM\src\galaxy_cpu.cpp -o C:\Galaxy-LM\test_gpu_qa.exe
if errorlevel 1 exit /b 1
C:\Galaxy-LM\test_gpu_qa.exe
