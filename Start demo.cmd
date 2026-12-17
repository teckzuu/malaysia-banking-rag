@echo off
cd /d "%~dp0"
uv run --no-project --python 3.14 --with-requirements requirements-preview.txt python demo.py
if errorlevel 1 pause
