@echo off
"%~dp0resnet18.exe" %*
set "code=%errorlevel%"
pause
exit /b %code%
