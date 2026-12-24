@echo off
setlocal enableextensions

set "ROOT=%~dp0.."
set "BUILD=%ROOT%\build"
set "VCVARS=T:\sys\VisualStudio\Community\VC\Auxiliary\Build\vcvars64.bat"
set "VSINSTALLDIR=T:\sys\VisualStudio\Community\"
set "WindowsSdkDir=T:\sys\VisualStudio\WK26100\"

if not exist "%VCVARS%" (
  echo [GM71] vcvars64.bat not found: %VCVARS%
  exit /b 2
)

call "%VCVARS%" >nul
if errorlevel 1 exit /b %errorlevel%

cmake -S "%ROOT%" -B "%BUILD%" -G "NMake Makefiles" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGM71_BUILD_SHARED=OFF ^
  -DGM71_ENABLE_CXX=ON ^
  -DGM71_ENABLE_TESTS=ON ^
  -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY ^
  -DCMAKE_C_STANDARD_LIBRARIES="kernel32.lib" ^
  -DCMAKE_CXX_STANDARD_LIBRARIES="kernel32.lib"
if errorlevel 1 exit /b %errorlevel%

cmake --build "%BUILD%" --parallel
if errorlevel 1 exit /b %errorlevel%

ctest --test-dir "%BUILD%" --output-on-failure
exit /b %errorlevel%
