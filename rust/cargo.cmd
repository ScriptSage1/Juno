@echo off
rem Runs cargo with what the PDF reader (MuPDF, built from source by mupdf-sys) needs on Windows:
rem the Visual Studio 2022 C++ tools (its v143 toolset; a newer Visual Studio may be installed beside it) and
rem libclang, which generates the bindings. libclang: python -m pip install --target rust\.tools libclang, then
rem move rust\.tools\clang\native to rust\.tools\libclang (git ignores rust\.tools).
setlocal
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VS="
for /f "usebackq delims=" %%i in (`"%VSWHERE%" -version [17.0^,18.0^) -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS (echo Visual Studio 2022 C++ build tools not found & exit /b 1)
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul
set "LIBCLANG_PATH=%~dp0.tools\libclang"
set "MUPDF_MSVC_PLATFORM_TOOLSET=v143"
set "PATH=%USERPROFILE%\.cargo\bin;%PATH%"
rem Keep this PC's folders (and so the user name) out of the programs: the compiler writes source paths into them.
rem RUSTFLAGS is split at spaces, so a folder with a space in its name is left as it is.
set "HERE=%~dp0"
set "HERE=%HERE:~0,-1%"
set "RUSTFLAGS=%RUSTFLAGS% -Clink-arg=/PDBALTPATH:%%_PDB%%"
if "%USERPROFILE: =%"=="%USERPROFILE%" set "RUSTFLAGS=%RUSTFLAGS% --remap-path-prefix=%USERPROFILE%=~"
if "%HERE: =%"=="%HERE%" set "RUSTFLAGS=%RUSTFLAGS% --remap-path-prefix=%HERE%=juno"
cargo %*
