param(
    [string]$Config = 'config/local-train.json',
    [switch]$CheckData
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    throw 'docs/LOCAL_TRAINING.md 안내에 따라 학습 환경을 먼저 설치해 주세요.'
}
Set-Location -LiteralPath $projectRoot
$trainingArgs = @('-m', 'lettuce_ai.train', 'train', '--config', $Config)
if ($CheckData) { $trainingArgs += '--check-data' }
& $pythonPath @trainingArgs
exit $LASTEXITCODE
