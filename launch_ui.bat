@echo off
rem Starts the desktop window (src/ui/app.py) with the project's own Python and no console window.
rem Anything the window prints when it fails to start goes to logs\ui.log (git ignores logs\).
rem Double-click it, or use the Desktop shortcut made by make_shortcut.ps1.
cd /d "%~dp0"
if not exist logs mkdir logs
if not exist face3d\Scripts\pythonw.exe (
    echo The virtual environment face3d was not found next to this file.> logs\ui.log
    echo Create it as described in the README, then start this file again.>> logs\ui.log
    start "" notepad logs\ui.log
    exit /b 1
)
start "" /b face3d\Scripts\pythonw.exe -m src.ui.app >> logs\ui.log 2>&1
