# Pushes the backend to a Hugging Face Space (Docker SDK).
# Usage: .\deploy\push_space.ps1 -Space your-username/moodlens-api
# Needs: `hf auth login` done once with a write token.
param([Parameter(Mandatory = $true)][string]$Space)
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stage = Join-Path $env:TEMP "moodlens-space"
if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory $stage | Out-Null

Copy-Item "$root\Dockerfile", "$root\.dockerignore", "$root\requirements.txt" $stage
Copy-Item "$root\deploy\huggingface\README.md" $stage
foreach ($dir in 'backend', 'configs', 'exports', 'checkpoints') { Copy-Item -Recurse "$root\$dir" $stage }
robocopy "$root\ml" "$stage\ml" /E /XD raw __pycache__ /NFL /NDL /NJH /NJS | Out-Null
Get-ChildItem $stage -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force
Remove-Item -Recurse -Force "$stage\backend\tests" -ErrorAction SilentlyContinue

hf repo create $Space --repo-type space --space-sdk docker --exist-ok
if ($LASTEXITCODE -ne 0) { throw "Could not create the Space $Space" }
hf upload $Space $stage . --repo-type space --commit-message "Deploy MoodLens API"
if ($LASTEXITCODE -ne 0) { throw "Upload to $Space failed" }
Write-Host "Pushed. Build logs: https://huggingface.co/spaces/$Space"
