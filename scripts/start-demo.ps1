$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'README 안내에 따라 가상환경과 패키지를 먼저 설치해 주세요.'
}
Set-Location -LiteralPath $projectRoot
& $pythonPath -m lettuce_ai.web @args
