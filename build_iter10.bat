@echo off
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul) else if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" (call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul)
nvcc -std=c++17 -O2 -arch=sm_89 C:\Galaxy-LM\cuda\galaxy_iter10_draft_exit.cu -o C:\Galaxy-LM\galaxy_iter10_draft_exit.exe
if errorlevel 1 exit /b 1
C:\Galaxy-LM\galaxy_iter10_draft_exit.exe
