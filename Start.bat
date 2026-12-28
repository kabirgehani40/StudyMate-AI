@echo off
cd /d "%~dp0"
docker build -t studymate .
if errorlevel 1 goto fail
docker run --rm -d -p 127.0.0.1:7860:7860 --name studymate-demo studymate
if errorlevel 1 goto fail
for /L %%i in (1,1,90) do (
 curl.exe -fs -o NUL http://localhost:7860/ && goto ready
 timeout /t 1 /nobreak >NUL
)
:fail
echo Check Docker Desktop, network and port 7860. If already running, open http://localhost:7860/
pause
exit /b 1
:ready
start "" http://localhost:7860/
echo To stop use docker stop studymate-demo
pause
