@echo off
chcp 65001 >nul
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 4
set "HIP_PATH=C:\therock-dist-windows-gfx1151-10.1.0"
set "PATH=%HIP_PATH%\bin;%HIP_PATH%\lib\llvm\bin;%PATH%"
cd /d "%~dp0" || exit /b 5
if not exist "..\..\bin" mkdir "..\..\bin"
hipcc.exe -O3 --offload-arch=gfx1151 -std=c++17 -shared -DMTE_HIP_EXPORTS -I. mte_hip_experts.v17.hip -lrocblas -o "..\..\bin\mte_hip_experts.dll"
exit /b %ERRORLEVEL%
