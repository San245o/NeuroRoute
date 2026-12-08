param(
    [switch]$SkipFrontendInstall
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    throw 'Virtual environment .venv not found. Create it first per README.md.'
}

if (-not (Test-Path '.env')) {
    Copy-Item '.env.example' '.env'
    Write-Warning 'Created .env from .env.example. Populate API keys and model IDs before running live inference.'
}

if (-not $SkipFrontendInstall -and -not (Test-Path 'frontend\node_modules')) {
    Push-Location 'frontend'
    npm install
    Pop-Location
}

$env:PYTHONPATH = Join-Path $Root 'backend'

Write-Host 'Starting NeuroRoute backend on http://127.0.0.1:8000 ...'
$backend = Start-Process -FilePath (Join-Path $Root '.venv\Scripts\python.exe') `
    -ArgumentList '-m', 'uvicorn', 'neuroroute.api:app', '--host', '127.0.0.1', '--port', '8000' `
    -WorkingDirectory $Root -PassThru

Write-Host 'Starting NeuroRoute frontend on http://127.0.0.1:5173 ...'
$frontend = Start-Process -FilePath 'npm.cmd' `
    -ArgumentList 'run', 'dev' `
    -WorkingDirectory (Join-Path $Root 'frontend') -PassThru

Write-Host 'Press Ctrl+C to stop both services.'
try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    if (-not $backend.HasExited) { Stop-Process -Id $backend.Id -Force }
    if (-not $frontend.HasExited) { Stop-Process -Id $frontend.Id -Force }
}
