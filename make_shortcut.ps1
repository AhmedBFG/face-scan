# Makes a Desktop shortcut "Face change prototype" that runs launch_ui.bat minimised (no console flash).
#   powershell -ExecutionPolicy Bypass -File make_shortcut.ps1
# Run it again after moving the project folder: the shortcut stores the full path.
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$desktop = [Environment]::GetFolderPath("Desktop")
$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop "Face change prototype.lnk"))
$link.TargetPath = Join-Path $root "launch_ui.bat"
$link.WorkingDirectory = $root
$link.WindowStyle = 7                     # minimised: the .bat closes at once, so no window is seen
$ico = Join-Path $root "src\ui\icon.ico"   # made by: python -m src.ui.icon
if (Test-Path $ico) { $link.IconLocation = $ico } else { $link.IconLocation = "$env:SystemRoot\System32\imageres.dll,109" }
$link.Description = "Compare face scans (non-clinical prototype)"
$link.Save()
Write-Output "Shortcut made: $($link.FullName)"
