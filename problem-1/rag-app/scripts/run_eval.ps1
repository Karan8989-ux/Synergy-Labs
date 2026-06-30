$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")
if (Test-Path ".venv\Scripts\Activate.ps1") {
    .\.venv\Scripts\Activate.ps1
}

if (-not $env:ANTHROPIC_API_KEY -and (Test-Path ".env")) {
    Write-Host "ANTHROPIC_API_KEY not found in current shell. Evaluation will run in offline fallback mode."
}

python evaluate.py
