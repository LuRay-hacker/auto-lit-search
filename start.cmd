@echo off
chcp 65001 >nul
cd /d "%~dp0"
uv run autolit serve --open
if errorlevel 1 pause
