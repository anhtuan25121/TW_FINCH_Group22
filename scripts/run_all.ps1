# Idempotent launcher for the whole pipeline (Windows PowerShell 5.1+).
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 [-Stage all|setup|data|test|notebooks|report]
# Each completed stage is recorded in .state.json; re-running skips completed stages unless -Force.
param([string]$Stage = "all", [switch]$Force)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
$py = ".venv\Scripts\python.exe"
$state = @{}
if (Test-Path .state.json) { (Get-Content .state.json -Raw | ConvertFrom-Json).PSObject.Properties | ForEach-Object { $state[$_.Name] = $_.Value } }
function Save-State { $state | ConvertTo-Json | Out-File -Encoding utf8 .state.json }
function Invoke-Stage([string]$name, [scriptblock]$body) {
    if ($Stage -ne "all" -and $Stage -ne $name) { return }
    if ($state.ContainsKey($name) -and -not $Force) { Write-Host "[skip] $name (done $($state[$name]))"; return }
    Write-Host "[run] $name"; & $body
    if ($LASTEXITCODE -ne 0 -and $null -ne $LASTEXITCODE) { throw "stage $name failed ($LASTEXITCODE)" }
    $state[$name] = (Get-Date).ToString("s"); Save-State
}
Invoke-Stage "setup" {
    if (-not (Test-Path $py)) { python -m venv .venv }
    & $py -m pip install -r requirements.txt
    & $py -m pip check
}
Invoke-Stage "data" {
    & $py -I -X utf8 scripts\fetch_data.py gesture
    & $py -I -X utf8 scripts\fetch_data.py authors      # resumable; rerun after interruption
    & $py -I -X utf8 scripts\prepare_data.py extract Hollywood_extended YTI
    & $py -I -X utf8 scripts\prepare_data.py cache Hollywood_extended YTI gesture
}
Invoke-Stage "test" { & $py -m pytest -q tests }
Invoke-Stage "notebooks" {
    $env:WANDB_MODE = "offline"
    foreach ($nb in "01_hollywood", "02_yti", "03_ablation", "04_gesture", "05_k_sensitivity") {
        & $py -X utf8 "notebooks\$nb.py"
        if ($LASTEXITCODE -ne 0) { throw "notebook $nb failed" }
    }
}
Invoke-Stage "report" { & $py -X utf8 report\build_report.py }
