@echo off
setlocal
cd /d "%~dp0"
if not defined EGO_PY set "EGO_PY=python"
if /i "%~1"=="full" goto full
if /i "%~1"=="tests" goto tests
"%EGO_PY%" -m experiments.bottleneck_temperature %*
exit /b %errorlevel%
:full
"%EGO_PY%" -m experiments.bottleneck "%~2"
exit /b %errorlevel%
:tests
"%EGO_PY%" -m unittest discover -s tests
exit /b %errorlevel%
