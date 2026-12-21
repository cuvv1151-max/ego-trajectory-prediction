@echo off
rem Round 9 parallel transport beside the ingest, restarted after network failures (amendment 02).
setlocal
cd /d "%~dp0.." || exit /b 1
if "%EGO_PY%"=="" set "EGO_PY=%USERPROFILE%\Documents\Codex\2026-12-02\referenced-chatgpt-conversation-this-is-an\work\.venv\Scripts\python.exe"
for /l %%i in (1,1,30) do (
  "%EGO_PY%" -u -m transport.round9_prefetch %* && goto done
  echo Prefetch stopped. Restart %%i of 30 in 60 seconds.
  timeout /t 60 /nobreak >nul
)
echo Prefetch did not finish after 30 restarts. The ingest continues on its own.
exit /b 1
:done
echo Prefetch finished.
exit /b 0
