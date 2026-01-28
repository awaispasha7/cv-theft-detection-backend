param(
  [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
$PidFile = Join-Path $PSScriptRoot ".backend.pid"

function Stop-Backend {
  if (Test-Path $PidFile) {
    $oldPid = Get-Content $PidFile | Select-Object -First 1
    if ($oldPid) {
      try { Stop-Process -Id $oldPid -Force -ErrorAction SilentlyContinue } catch {}
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
  }

  $p = (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1).OwningProcess
  if ($p) {
    try { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } catch {}
  }
}

Stop-Backend

Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path ".\venv\Scripts\python.exe")) {
  Write-Error "Venv not found at .\venv\Scripts\python.exe"
  exit 1
}

Write-Host "Starting backend on port $Port..."
$proc = Start-Process -FilePath ".\venv\Scripts\python.exe" `
  -ArgumentList @("-m","uvicorn","services.api.main:app","--host","0.0.0.0","--port",$Port) `
  -NoNewWindow -PassThru

Set-Content -Path $PidFile -Value $proc.Id
Write-Host "Backend started. PID=$($proc.Id)"

