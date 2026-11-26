# Creates "LabGuard AI" and "Stop LabGuard" shortcuts on the desktop (with the LabGuard icon).
#   powershell -ExecutionPolicy Bypass -File tools\create_shortcut.ps1
$root = Split-Path -Parent $PSScriptRoot
$desktop = [Environment]::GetFolderPath("Desktop")
$shell = New-Object -ComObject WScript.Shell

$s = $shell.CreateShortcut((Join-Path $desktop "LabGuard AI.lnk"))
$s.TargetPath = "powershell.exe"
$s.Arguments = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$root\tools\start_labguard.ps1`""
$s.WorkingDirectory = $root
$s.IconLocation = "$root\assets\labguard.ico,0"
$s.Description = "LabGuard AI - laboratory safety monitoring"
$s.WindowStyle = 7   # minimized
$s.Save()

$t = $shell.CreateShortcut((Join-Path $desktop "Stop LabGuard.lnk"))
$t.TargetPath = "$root\StopLabGuard.bat"
$t.WorkingDirectory = $root
$t.IconLocation = "$root\assets\labguard.ico,0"
$t.Description = "Stop LabGuard AI cameras and application"
$t.Save()
Write-Output "Shortcuts created on $desktop"
