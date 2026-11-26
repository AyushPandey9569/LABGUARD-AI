# Starts the LabGuard AI application (no console windows) and opens it in its own app window.
# Used by LabGuard.bat and the desktop shortcut.
$ErrorActionPreference = "SilentlyContinue"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Test-App {
    try { Invoke-WebRequest -UseBasicParsing "http://localhost:8501/_stcore/health" -TimeoutSec 2 | Out-Null; return $true }
    catch { return $false }
}

# Python 3.12 has the app's packages; fall back to whatever "python" is.
$py = (& py -3.12 -c "import sys; print(sys.executable)" 2>$null)
if (-not $py) { $py = (Get-Command python).Source }

if (-not (Test-App)) {
    New-Item -ItemType Directory -Force (Join-Path $root "data\logs") | Out-Null
    Start-Process -FilePath $py -ArgumentList "-m", "streamlit", "run", "dashboard\app.py" `
        -WorkingDirectory $root -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $root "data\logs\app.log") `
        -RedirectStandardError (Join-Path $root "data\logs\app.err.log")
    for ($i = 0; $i -lt 60 -and -not (Test-App); $i++) { Start-Sleep -Milliseconds 500 }
}

# Edge "app mode" gives LabGuard its own window without browser tabs and address bar.
$edge = @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
          "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($edge) {
    Start-Process $edge -ArgumentList "--app=http://localhost:8501", "--window-size=1440,900"
} else {
    Start-Process "http://localhost:8501"
}
