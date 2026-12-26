param(
    [Parameter(Mandatory=$true)][ValidatePattern('^[a-z0-9-]+$')][string]$Label,
    [string]$Exe = 'build/v5-journal/spec150.exe',
    [switch]$VectorExperts,
    [switch]$FusedVerification,
    [switch]$PromptVocab,
    [switch]$CodeVocab,
    [switch]$RotateState,
    [switch]$FutureKV,
    [switch]$PleRows,
    [switch]$MixRows,
    [switch]$QueueReplay,
    [switch]$LaneSelector,
    [switch]$DirectJournal,
    [switch]$PrimeGraphs,
    [switch]$ShortGate,
    [switch]$VectorGate,
    [switch]$PackMix,
    [switch]$PackOutput,
    [switch]$WarpCombine,
    [switch]$SplitPages,
    [string]$SourceRanks,
    [switch]$Quad,
    [switch]$Calibrated,
    [switch]$BatchedRouter,
    [switch]$RouteCodes,
    [switch]$ScalarFast,
    [switch]$Panels,
    [switch]$FastAttention,
    [switch]$Loan,
    [switch]$HostPack,
    [switch]$HostSix,
    [switch]$SplitFill,
    [switch]$DraftWorkspace,
    [switch]$ByteGate,
    [switch]$JointPanels,
    [switch]$StaticQ8,
    [switch]$SingleGate,
    [switch]$PageFilter,
    [switch]$MultiRow,
    [switch]$LaneMixer,
    [switch]$BiasGate,
    [switch]$DraftTiles,
    [switch]$SignedDown,
    [switch]$SignedHead,
    [switch]$FinishDown,
    [switch]$TensorWindow,
    [switch]$FinishGate,
    [switch]$FinishPanel,
    [switch]$TileNorm,
    [switch]$GroupThree,
    [switch]$ShiftGate,
    [switch]$TileHead,
    [switch]$RowQ8,
    [switch]$ScorePanel,
    [switch]$RoutePanel,
    [switch]$PanelDown,
    [switch]$ColdGate,
    [switch]$ColdSeparate,
    [switch]$ShareHead,
    [switch]$InterleaveGate,
    [switch]$PromptExperts,
    [switch]$SingleOverlap,
    [string]$WidthMs,
    [int]$MarginalRate,
    [switch]$HcVec,
    [switch]$FloatMatrices,
    [switch]$HotExperts,
    [switch]$MaskRoutes,
    [switch]$DualGate,
    [switch]$BatchQ8,
    [switch]$GraphList,
    [switch]$QueueCommit,
    [switch]$GroupDraft,
    [switch]$SharedGroup,
    [switch]$WideSweep,
    [switch]$HostLoad,
    [ValidateRange(0,20)][int]$HostWorkers=0,
    [int]$Vocab = 65536
)
$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot -Parent)
$oldExe = $env:QWEN_EXE
try {
    $name = "v4-$Label"
    $path = "build/$name.exe"
    $gate = "results/$Label-gate.txt"
    if ((Test-Path $path) -or (Test-Path $gate)) { throw 'Use a new label to preserve the existing evidence' }
    $options = @('--vocab', "$Vocab", '--fresh', '--adaptive', '--split-attn', '--vector-head', '--phase', '--rank', '--pad-banks')
    if ($BatchedRouter) { $options += '--router' }
    if ($RouteCodes) { $options += '--route-codes' }
    if ($ScalarFast) { $options += '--scalar-fast' }
    if ($Panels) { $options += '--panels' }
    if ($FastAttention) { $options += '--fast-attn' }
    if ($Loan) { $options += '--loan' }
    if ($HostPack) { $options += '--host-pack' }
    if ($HostSix) { $options += '--host-six' }
    if ($SplitFill) { $options += '--split-fill' }
    if ($JointPanels) { $options += '--joint-panels' }
    if ($ByteGate) { $options += '--byte-gate' }
    if ($DraftWorkspace) { $options += '--draft-workspace' }
    if ($WidthMs) { $options += @('--width-ms',$WidthMs) }
    if ($MarginalRate) { $options += @('--marginal-rate',"$MarginalRate") }
    if ($HcVec) { $options += '--hc-vec' }
    if ($FloatMatrices) { $options += '--float-matrices' }
    if ($HotExperts) { $options += @('--expert-keep','96','--expert-prefix','0.001') }
    if ($MaskRoutes) { $options += '--mask-routes' }
    if ($DualGate) { $options += '--dual-gate' }
    if ($PageFilter) { $options += '--page-filter' }
    if ($InterleaveGate) { $options += '--interleave-gate' }
    if ($ShareHead) { $options += '--share-head' }
    if ($LaneMixer) { $options += '--lane-mixer' }
    if ($BiasGate) { $options += '--bias-gate' }
    if ($DraftTiles) { $options += '--draft-tiles' }
    if ($SignedDown) { $options += '--signed-down' }
    if ($SignedHead) { $options += '--signed-head' }
    if ($FinishDown) { $options += '--finish-down' }
    if ($TensorWindow) { $options += '--tensor-window' }
    if ($FinishGate) { $options += '--finish-gate' }
    if ($FinishPanel) { $options += '--finish-panel' }
    if ($TileNorm) { $options += '--tile-norm' }
    if ($GroupThree) { $options += '--group-three' }
    if ($ShiftGate) { $options += '--shift-gate' }
    if ($TileHead) { $options += '--tile-head' }
    if ($RowQ8) { $options += '--row-q8' }
    if ($ScorePanel) { $options += '--score-panel' }
    if ($RoutePanel) { $options += '--route-panel' }
    if ($PanelDown) { $options += '--panel-down' }
    if ($ColdGate) { $options += '--cold-gate' }
    if ($ColdSeparate) { $options += '--cold-separate' }
    if ($MultiRow) { $options += '--multi-row' }
    if ($PromptExperts) { $options += '--prompt-experts' }
    if ($SingleGate) { $options += '--single-gate' }
    if ($SingleOverlap) { $options += '--single-overlap' }
    if ($StaticQ8) { $options += '--static-q8' }
    if ($BatchQ8) { $options += '--batch-q8' }
    if ($GraphList) { $options += '--graph-list' }
    if ($QueueCommit) { $options += '--queue-commit' }
    if ($GroupDraft) { $options += '--group-draft' }
    if ($SharedGroup) { $options += '--shared-group' }
    if ($HostLoad -and !$HostWorkers) { throw 'HostLoad requires a positive worker count' }
    if ($HostWorkers) { $options += @('--host-workers',"$HostWorkers") }
    if ($HostLoad) { $options += '--host-load' }
    if ($WideSweep) { $options += '--wide-sweep' }
    if ($Quad) { $options += '--quad' }
    if ($Calibrated) { $options += '--calibrated' }
    if ($PromptVocab -or $CodeVocab -or $SourceRanks) { $options += '--prompt-vocab' }
    if ($CodeVocab -or $SourceRanks) { $options += '--code-vocab' }
    if ($SourceRanks) {
        if (!(Test-Path -LiteralPath $SourceRanks -PathType Leaf)) { throw 'Missing source ranks' }
        $options += @('--source-ranks', $SourceRanks)
    }
    if ($VectorExperts) { $options += '--vector-experts' }
    if ($RotateState) { $options += '--rotate-state' }
    if ($FutureKV) { $options += '--future-kv' }
    if ($PleRows) { $options += '--ple-rows' }
    if ($MixRows) { $options += '--mix-rows' }
    if ($QueueReplay) { $options += '--queue-replay' }
    if ($LaneSelector) { $options += '--lane-selector' }
    if ($DirectJournal) { $options += '--direct-journal' }
    if ($PrimeGraphs) { $options += '--prime-graphs' }
    if ($ShortGate) { $options += '--short-gate' }
    if ($VectorGate) { $options += '--vector-gate' }
    if ($SplitPages) { $options += '--split-pages' }
    if ($PackMix) { $options += '--pack-mix' }
    if ($PackOutput) { $options += '--pack-output' }
    if ($WarpCombine) { $options += '--warp-combine' }
    if ($FusedVerification) {
        $options += @('--fuse-hc','--overlap-qsa','--overlap-replay','--graph-commit')
    }
    Copy-Item -LiteralPath $Exe -Destination $path
    $env:QWEN_EXE = (Resolve-Path $path).Path
    foreach ($trial in @('a','b')) {
        if (Get-Process -Name 'v6-verify','spec150','blockcost','proposal','nsys','ncu' -ErrorAction SilentlyContinue) { throw 'GPU experiment active' }
        $log = "results/$Label-$trial-status.txt"
        python tools/spec150.py "$name-$trial" @options *> $log
        if ($LASTEXITCODE) { Get-Content $log -Tail 10; throw "failed $trial" }
        Get-Content $log -Tail 15
    }
    python tests/specgate150.py "$name-a" "$name-b" *> $gate
    $code = $LASTEXITCODE
    Get-Content $gate -Tail 6
    exit $code
} finally {
    $env:QWEN_EXE = $oldExe
    Pop-Location
}
