@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "MODE=%~1"
if not "%~2"=="" goto usage
if not defined MODE goto inspect
if /i "%MODE%"=="--check" goto inspect
if /i "%MODE%"=="--setup-upload" goto inspect
:usage
echo Usage: start_demo.cmd [--check ^| --setup-upload]
goto fail

:inspect
set "READY="
set "P="
for %%F in (baseline.py retrieval_demo.py dino_encoder.py requirements.txt demo\requirements.txt) do if not exist "%%F" (
 echo Missing %%F. Extract the full source tree first.
 goto fail
)
for %%D in (roxford5k rparis6k) do call :dataset %%D
if not defined READY (
 echo No usable dataset found. See README - Windows Quick Start.
 goto fail
)
rem Preserve existing environments. A copied venv can point to a missing base Python.
for %%E in (.venv .venv-demo) do if not defined P call :probe %%E
if defined P goto dependencies
echo No working project environment with 64-bit Python 3.12.
if /i "%MODE%"=="--check" goto fail
set "ENV_DIR=.venv"
if exist ".venv" set "ENV_DIR=.venv-demo"
if exist "%ENV_DIR%" (
 echo Both environment paths already exist. Back up an unusable one and retry.
 goto fail
)
py -3.12 -I -c "import sys,struct; sys.exit((sys.version_info[:2],struct.calcsize('P')) != ((3,12),8))" >nul 2>&1
if errorlevel 1 goto usepython
py -3.12 -m venv "%ENV_DIR%"
goto created
:usepython
python -I -c "import sys,struct; sys.exit((sys.version_info[:2],struct.calcsize('P')) != ((3,12),8))" >nul 2>&1
if errorlevel 1 (
 echo Install 64-bit Python 3.12 for Windows, then run this script again.
 goto fail
)
python -m venv "%ENV_DIR%"
:created
if errorlevel 1 goto envfailed
call :probe %ENV_DIR%
if not defined P goto envfailed

:dependencies
echo Using %P%
call :basic
if not errorlevel 1 goto ready
echo Missing or incompatible demo packages.
if /i "%MODE%"=="--check" goto fail
"%P%" -m pip install -r requirements.txt -r demo\requirements.txt || goto fail
call :basic || goto fail
:ready
if /i "%MODE%"=="--setup-upload" goto upload
"%P%" -c "import importlib.util as u,sys; sys.exit(not all(u.find_spec(x) for x in ('torch','torchvision','transformers')))" >nul 2>&1
if errorlevel 1 echo Official queries are available. For uploads, run start_demo.cmd --setup-upload.
if /i "%MODE%"=="--check" goto done
"%P%" -m streamlit run retrieval_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto fail
goto done

:upload
call :uploadimports
if not errorlevel 1 goto uploadready
"%P%" -m pip install transformers==4.48.3 || goto fail
echo Installing CPU PyTorch for uploads. For CUDA, follow README section 1 instead.
"%P%" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu || goto fail
call :uploadimports || goto fail
:uploadready
echo Upload libraries imported. First upload also needs matching DINOv2 weights.
goto done

:probe
if not exist "%~1\Scripts\python.exe" exit /b 0
"%~1\Scripts\python.exe" -I -c "import sys,struct,pathlib; sys.exit(not (sys.version_info[:2]==(3,12) and struct.calcsize('P')==8 and pathlib.Path(sys.prefix).resolve()==pathlib.Path(sys.argv[1]).resolve() and sys.prefix!=sys.base_prefix))" "%~1" >nul 2>&1
if not errorlevel 1 set "P=%~1\Scripts\python.exe"
exit /b 0

:basic
"%P%" -c "import numpy,PIL,streamlit,sys; sys.exit((numpy.__version__,PIL.__version__,streamlit.__version__)!=('1.26.4','11.3.0','1.50.0'))" >nul 2>&1
exit /b %errorlevel%
:uploadimports
"%P%" -c "import torch; from torchvision.transforms.functional import normalize,to_tensor; from transformers import AutoModel; from transformers.models.dinov2.modeling_dinov2 import Dinov2Model" >nul 2>&1
exit /b %errorlevel%

:dataset
set "DATA_DIR="
for %%D in ("raw\%1" "%1") do if not defined DATA_DIR if exist "%%~D\gnd_%1.pkl" if not exist "%%~D\gnd_%1.pkl\*" (
 dir /s /b /a-d "%%~D\jpg\*.jpg" >nul 2>&1 && set "DATA_DIR=%%~D"
)
if not defined DATA_DIR goto missing
echo %1: using %DATA_DIR%.
set "FOUND_CACHE="
for %%S in (full smoke) do for %%T in (cls gem) do for %%F in ("cache\%1_dinos14_*_%%T_%%S.npz") do if exist "%%~fF" (
 echo %1: found %%~nxF.
 if "%%S"=="full" if not exist "results\%%~nF.json" echo   Missing matching results JSON for displayed mAP.
 if "%%S"=="smoke" echo   Smoke test only. Use a full cache for course metrics.
 set "READY=1"
 set "FOUND_CACHE=1"
)
if not defined FOUND_CACHE echo %1: missing DINOv2 features under cache.
exit /b 0
:missing
echo %1: missing gnd_%1.pkl or jpg images. Checked raw\%1 and %1.
exit /b 0
:envfailed
echo Could not create a usable environment. Check free space and write permission.
:fail
if not defined MODE pause
popd
exit /b 1
:done
popd
exit /b 0
