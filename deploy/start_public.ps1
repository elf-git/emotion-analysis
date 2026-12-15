# Runs the MoodLens backend on this PC and exposes it through ngrok for the Vercel site.
# Usage: .\deploy\start_public.ps1 -Origin https://your-site.vercel.app
# Needs once: ngrok config add-authtoken <token>
param([Parameter(Mandatory = $true)][string]$Origin)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

$env:CORS_ORIGINS = "$Origin,http://localhost:3000,http://127.0.0.1:3000"
$backend = Start-Process python -ArgumentList '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', '8000' `
    -WorkingDirectory $root -PassThru -NoNewWindow
try {
    # The free plan's dev domain is fixed per account, so the URL stays the same across restarts
    ngrok http 8000
} finally {
    Stop-Process -Id $backend.Id -ErrorAction SilentlyContinue
}
