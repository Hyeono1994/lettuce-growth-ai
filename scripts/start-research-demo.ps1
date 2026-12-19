param(
    [int]$Port = 8765,
    [string]$Device = '0',
    [switch]$LegacyMaskRcnn,
    [switch]$StageCandidate
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$pythonPath = Join-Path $projectRoot '.venv/Scripts/python.exe'

if ($LegacyMaskRcnn -or $StageCandidate) {
    if (-not $PSBoundParameters.ContainsKey('Port')) {
        $Port = if ($StageCandidate) { 8771 } else { 8769 }
    }
    if (-not $PSBoundParameters.ContainsKey('Device')) { $Device = 'cuda' }
    $maskPath = Join-Path $projectRoot 'runs/lettuce-mask-v001/best.pth'
    $stagePath = Join-Path $projectRoot 'runs/crop-stage-v001/final.pth'
    $stageArgs = @()
    if ($StageCandidate) {
        $stagePath = Join-Path $projectRoot 'runs/stage-mask-adaptation-v001/paired-mask.pth'
        $stageBackbone = Join-Path $projectRoot 'models/dinov2-vits14-20231201'
        $stageArgs = @('--stage-backbone', $stageBackbone)
    }
    $agePath = Join-Path $projectRoot 'runs/crop-age-v002/final.pth'
    $identityPath = Join-Path $projectRoot 'data/processed/yolo-pilot-v001/1st/physical-identity-status.json'
    foreach ($itemPath in @($pythonPath, $maskPath, $stagePath, $agePath, $identityPath)) {
        if (-not (Test-Path -LiteralPath $itemPath)) {
            throw '레거시 Mask R-CNN 모델을 먼저 준비해 주세요. docs/AGE_REGRESSION.md 참조.'
        }
    }
    Set-Location -LiteralPath $projectRoot
    $evaluationPath = Join-Path $projectRoot 'runs/crop-age-v002/second-season-test-v001/metrics.json'
    $evaluationArgs = @()
    if (Test-Path -LiteralPath $evaluationPath) { $evaluationArgs = @('--age-evaluation', $evaluationPath) }
    & $pythonPath -m lettuce_ai.web --port $Port --weights $maskPath --stage-weights $stagePath --age-weights $agePath --identity-status $identityPath --device $Device --research @stageArgs @evaluationArgs
    exit $LASTEXITCODE
}

$maskPath = Join-Path $projectRoot 'runs/yolo_seg/lettuce_seg/weights/best.pt'
$stagePath = Join-Path $projectRoot 'runs/stage_yolo_dino/paired-yolo-dino.pth'
$stageBackbone = Join-Path $projectRoot 'models/dinov2-vits14-20231201'
$agePath = Join-Path $projectRoot 'runs/dat_yolo/dat-model.joblib'

foreach ($itemPath in @($pythonPath, $maskPath, $stagePath, (Join-Path $stageBackbone 'artifact.json'), $agePath)) {
    if (-not (Test-Path -LiteralPath $itemPath)) {
        throw "통합 시연 파일이 없습니다: $itemPath (YOLO11s-seg, DINOv2 단계, DAT Ridge 체크포인트를 확인해 주세요.)"
    }
}

Set-Location -LiteralPath $projectRoot
& $pythonPath -m lettuce_ai.web --port $Port --weights $maskPath --stage-weights $stagePath --stage-backbone $stageBackbone --age-weights $agePath --device $Device --research
