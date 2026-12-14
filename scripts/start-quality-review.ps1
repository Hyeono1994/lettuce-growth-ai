param([int]$Port = 8770)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$configPath = Join-Path $projectRoot 'config/local-error-audit-v001.json'
if (-not (Test-Path -LiteralPath $pythonPath) -or -not (Test-Path -LiteralPath $configPath)) {
    throw '로컬 오류 진단 자료를 먼저 준비해 주세요. docs/ERROR_AUDIT.md 참조.'
}
Set-Location -LiteralPath $projectRoot
& $pythonPath -m lettuce_ai.error_audit --config $configPath --serve --port $Port
