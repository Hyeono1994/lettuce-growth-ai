param([int]$Port = 8769, [string]$Device = 'cuda', [switch]$StageCandidate)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'
$maskPath = Join-Path $projectRoot 'runs/lettuce-mask-v001/best.pth'
$stagePath = Join-Path $projectRoot 'runs/crop-stage-v001/final.pth'
$stageArgs = @()
if ($StageCandidate) {
    if (-not $PSBoundParameters.ContainsKey('Port')) { $Port = 8771 }
    $stagePath = Join-Path $projectRoot 'runs/stage-mask-adaptation-v001/paired-mask.pth'
    $stageBackbone = Join-Path $projectRoot 'models/dinov2-vits14-20231201'
    $stageArgs = @('--stage-backbone', $stageBackbone)
}
$agePath = Join-Path $projectRoot 'runs/crop-age-v002/final.pth'
$identityPath = Join-Path $projectRoot 'data/processed/yolo-pilot-v001/1st/physical-identity-status.json'
foreach ($itemPath in @($pythonPath, $maskPath, $stagePath, $agePath, $identityPath)) {
    if (-not (Test-Path -LiteralPath $itemPath)) {
        throw '로컬 환경과 학습 모델을 먼저 준비해 주세요. docs/AGE_REGRESSION.md 참조.'
    }
}
if ($StageCandidate -and -not (Test-Path -LiteralPath (Join-Path $stageBackbone 'artifact.json'))) {
    throw 'DINOv2 가중치와 로컬 소스를 먼저 준비해 주세요. docs/DINO_STAGE.md 참조.'
}
Set-Location -LiteralPath $projectRoot
$evaluationPath = Join-Path $projectRoot 'runs/crop-age-v002/second-season-test-v001/metrics.json'
$evaluationArgs = @()
if (Test-Path -LiteralPath $evaluationPath) { $evaluationArgs = @('--age-evaluation', $evaluationPath) }
& $pythonPath -m lettuce_ai.web --port $Port --weights $maskPath --stage-weights $stagePath --age-weights $agePath --identity-status $identityPath --device $Device --research @stageArgs @evaluationArgs
