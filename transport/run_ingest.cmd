@echo off
rem Round 9 test ingest with automatic restarts after network failures (amendment 02).
setlocal
cd /d "%~dp0.." || exit /b 1
if "%EGO_PY%"=="" set "EGO_PY=%USERPROFILE%\Documents\Codex\2026-12-02\referenced-chatgpt-conversation-this-is-an\work\.venv\Scripts\python.exe"
set "MAP=%~1"
if "%MAP%"=="" set "MAP=E:\nuplan\maps\us-nv-las-vegas-strip\9.15.1915\map.gpkg"
for /l %%i in (1,1,30) do (
  "%EGO_PY%" -u -m tools.round9_ingest "%MAP%" && goto done
  echo Ingest stopped. Restart %%i of 30 in 60 seconds.
  timeout /t 60 /nobreak >nul
)
echo Ingest did not finish after 30 restarts. Check the messages above.
exit /b 1
:done
echo Ingest complete: results\round9_test_ingest.json
exit /b 0
