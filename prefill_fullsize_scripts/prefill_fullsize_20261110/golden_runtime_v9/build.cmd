@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b %errorlevel%
cl.exe /nologo /O2 /openmp /LD /std:c++17 /fp:strict sa_dual_mac.cpp /Fe:sa_dual_mac.dll /Fo:sa_dual_mac.obj
exit /b %errorlevel%
