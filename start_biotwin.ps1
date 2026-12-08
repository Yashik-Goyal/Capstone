$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = Join-Path $Root "venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment Python not found at $Python"
}

Write-Host "Ensuring live bridge config (.biotwin_bridge.json) for bdt-node-01..."
& $Python (Join-Path $Root "backend\manage.py") setup_live_bridge --device bdt-node-01

Write-Host "Starting Django ML Dashboard (http://127.0.0.1:8000) in a new window..."
Start-Process -FilePath $Python -ArgumentList "manage.py", "runserver", "0.0.0.0:8000" -WorkingDirectory (Join-Path $Root "backend")

Write-Host "Starting ESP32 Live Receiver + ML Bridge (http://localhost:8765)..."
& $Python (Join-Path $Root "bdt_server.py") --port 8765 --data (Join-Path $Root "bdt_data")
