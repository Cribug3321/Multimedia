@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "P=.venv\Scripts\python.exe"
set "READY="
set "OK="
for %%F in (baseline.py retrieval_demo.py dino_encoder.py requirements.txt demo\requirements.txt) do if not exist "%%F" (
 echo Missing %%F. Extract the full project first.
 goto fail
)
if exist "%P%" goto verify
echo Missing .venv - Python 3.12 is required.
if /i "%~1"=="--check" goto data
if exist .venv goto broken
py -3.12 -V >nul 2>&1
if errorlevel 1 (
 python -c "import sys; assert sys.version_info[:2]==(3,12)" || goto broken
 python -m venv .venv
) else (
 py -3.12 -m venv .venv
)
if errorlevel 1 goto broken
:verify
"%P%" -V || goto broken
"%P%" -c "import numpy,PIL,streamlit; assert streamlit.__version__=='1.50.0'" >nul 2>&1
if not errorlevel 1 goto ready
echo Missing Demo dependencies.
if /i "%~1"=="--check" goto data
"%P%" -m pip install -r requirements.txt -r demo\requirements.txt || goto fail
"%P%" -c "import numpy,PIL,streamlit" || goto fail
:ready
set "OK=1"
"%P%" -c "import importlib.util as u; assert all(u.find_spec(x) for x in ('torch','torchvision','transformers'))" >nul 2>&1
if errorlevel 1 echo Uploads need extra packages. See README section 1.
:data
for %%D in (roxford5k rparis6k) do call :inspect %%D
if not defined READY goto setup
if not defined OK goto fail
if /i "%~1"=="--check" goto done
"%P%" -m streamlit run retrieval_demo.py --server.address 127.0.0.1 --browser.gatherUsageStats false
if errorlevel 1 goto fail
:done
popd
exit /b 0
:inspect
if not exist "raw\%1\gnd_%1.pkl" goto missing
dir /s /b /a-d "raw\%1\jpg\*.jpg" >nul 2>&1 || goto missing
for %%S in (full smoke) do for %%T in (cls gem) do if exist "cache\%1_dinos14_*_%%T_%%S.npz" (
 echo %1: images, annotation and %%S cache found.
 set "READY=1"
 exit /b 0
)
echo %1: missing DINOv2 cache.
exit /b 0
:missing
echo %1: missing images or annotation.
exit /b 0
:setup
echo See README Quick Start. Copy one dataset and its cache or prepare Oxford with CUDA:
echo   %P% prepare.py --dataset roxford5k --archive oxbuild_images.tgz
echo   %P% baseline.py check --dataset roxford5k
echo   %P% baseline.py full --dataset roxford5k --side 518 --pooling cls
goto fail
:broken
echo Check Python 3.12 and write access. Back up a broken .venv before retrying.
:fail
if /i not "%~1"=="--check" pause
popd
exit /b 1