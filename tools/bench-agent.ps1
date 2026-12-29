# Run locally from any directory with one model process at a time.
param(
    [ValidateSet('report','async','cache','release','invoices','reopen','archive','cursor','retry','transfers','rollout','ledger','hot','pytest','wheels','workday','all')][string]$Case='all',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Tag=(Get-Date -Format yyyyMMdd-HHmmss),
    [switch]$Build,
    [switch]$Pages,
    [switch]$Count,
    [switch]$Smoke,
    [string]$Candidate,
    [switch]$GroupDraft,
    [switch]$KnownInput,
    [switch]$WindowKV,
    [switch]$HostSix,
    [switch]$SplitFill,
    [switch]$DraftWorkspace,
    [switch]$ByteGate,
    [switch]$JointPanels,
    [switch]$StaticQ8,
    [switch]$SingleGate,
    [switch]$PageFilter,
    [switch]$SkipUncertain,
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
    [switch]$RowAging,
    [switch]$AcceptFence,
    [switch]$ShareHead,
    [int]$DraftRows=65536,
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
    [switch]$TailSkip,
    [switch]$ResidualQ8,
    [switch]$NarrowQ8,
    [switch]$PairRoutes,
    [switch]$RouteWindow,
    [switch]$FourChunks,
    [switch]$FusedPanel,
    [switch]$SixChunks,
    [switch]$DrainSweep,
    [switch]$FoldQ8,
    [switch]$CompactDown,
    [switch]$LeanReserve,
    [switch]$QuadGate,
    [switch]$Q6Blocks,
    [switch]$PackNorm,
    [switch]$QuadIndex,
    [switch]$PrefillSelect,
    [switch]$PromptTaps,
    [switch]$LaneDelta,
    [switch]$FoldQ6,
    [switch]$FoldMixer,
    [switch]$InjectMixer,
    [switch]$TripleGate,
    [switch]$EightChunks,
    [switch]$StreamNarrow,
    [switch]$TenChunks,
    [switch]$ReusePrefill,
    [switch]$ParityPrompt,
    [switch]$SignedPrompt,
    [switch]$BoundedValues,
    [switch]$PromptFilter,
    [switch]$QuadValues,
    [switch]$PairValues,
    [switch]$RetirePrefill,
    [switch]$Q8Pairs,
    [switch]$GroupDelta,
    [switch]$EightHeads,
    [switch]$HostOverlap,
    [ValidateRange(1,20)][int]$HostWorkers=8,
    [ValidateRange(640,1048576)][int]$MinFreeVramMiB,
    [ValidateRange(16384,1048576)][int]$MinFreeRamMiB,
    [switch]$ZipDown,
    [switch]$ZipQ8,
    [switch]$WideQ4,
    [ValidateRange(0,1)][double]$DrawWeight,
    [switch]$DrawTrace,
    [switch]$RouteTrace,
    [switch]$ShapeQ8,
    [switch]$PackMix,
    [switch]$PackOutput,
    [switch]$WarpCombine,
    [switch]$SplitPages,
    [string]$SourceRanks,
    [switch]$InterleaveGate,
    [switch]$PromptExperts,
    [switch]$SingleOverlap,
    [ValidateRange(0,96)][int]$ProtectedExperts=96,
    [string]$WidthMs,
    [int]$MarginalRate,
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$HistoryLabel,
    [switch]$Frozen
)
$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
if ($Case -eq 'workday' -and !($DraftTiles -or $BiasGate -or $MultiRow -or $LaneMixer -or $ShareHead -or $Pages -or $SignedDown -or $SignedHead -or $Smoke)) {
    $SignedDown = $SignedHead = $true
}
if ($PackNorm -and (!$ResidualQ8 -or $FoldQ8)) { throw '-PackNorm requires -ResidualQ8 without -FoldQ8' }
if ($Q6Blocks -and !$QuadGate) { throw '-Q6Blocks requires -QuadGate' }
if ($QuadGate -and !$CompactDown) { throw '-QuadGate requires -CompactDown' }
if ($CompactDown -and !$SixChunks) { throw '-CompactDown requires -SixChunks' }
if ($FoldQ8 -and !$ResidualQ8) { throw '-FoldQ8 requires -ResidualQ8' }
if ($DrainSweep -and !$SixChunks) { throw '-DrainSweep requires -SixChunks' }
if ($SixChunks -and !$FusedPanel) { throw '-SixChunks requires -FusedPanel' }
if ($ReusePrefill) {
    if (!$EightChunks -or $TenChunks -or !$InjectMixer -or $Q8Pairs -or $SignedPrompt -or $ParityPrompt) {
        throw '-ReusePrefill requires eight chunks, injected mixer and ordinary zipped Q8'
    }
    $ZipQ8 = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/split192/spec150.exe' }
}
if ($ParityPrompt) {
    if ($Q8Pairs -or $SignedPrompt) { throw '-ParityPrompt conflicts with -Q8Pairs and -SignedPrompt' }
    $ZipQ8 = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/parity179/spec150.exe' }
}
if ($TenChunks -and !$EightChunks) { throw '-TenChunks requires -EightChunks' }
if ($EightChunks) {
    if (!$DrainSweep -or !$QuadGate -or $TripleGate -or $FoldQ6 -or $Q6Blocks) {
        throw '-EightChunks requires -DrainSweep and the ordinary -QuadGate'
    }
    if (!$Build -and !$Candidate) { $Candidate = 'build/eight147/spec150.exe' }
}
if ($SignedPrompt) {
    if ($Q8Pairs) { throw '-SignedPrompt conflicts with -Q8Pairs' }
    $ZipQ8 = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/signed142/spec150.exe' }
}
if ($BoundedValues -or $PromptFilter) {
    if ($BoundedValues -and (!$PairValues -or $QuadValues)) {
        throw '-BoundedValues requires -PairValues without -QuadValues'
    }
    if ($PromptFilter) {
        if ($PrefillSelect) { throw '-PromptFilter conflicts with -PrefillSelect' }
        $ScorePanel = $true
    }
    if (!$Build -and !$Candidate) { $Candidate = 'build/bound137/spec150.exe' }
}
if ($QuadValues) {
    if (!$PairValues) { throw '-QuadValues requires -PairValues' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/quads133/spec150.exe' }
}
if ($PairValues) {
    if ($EightHeads) { throw '-PairValues conflicts with -EightHeads' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/pairs131/spec150.exe' }
}
if ($TripleGate) {
    if (!$QuadGate -or $FoldQ6) { throw '-TripleGate requires -QuadGate without -FoldQ6' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/gate121/spec150.exe' }
}
if ($InjectMixer) {
    if (!$FoldMixer) { throw '-InjectMixer requires -FoldMixer' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/inject117/spec150.exe' }
}
if ($FoldMixer) {
    if (!$PackNorm) { throw '-FoldMixer requires -PackNorm' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/mix114/spec150.exe' }
}
if ($FoldQ6) {
    if (!$QuadGate -or $Q6Blocks) { throw '-FoldQ6 requires -QuadGate without -Q6Blocks' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/fold112/spec150.exe' }
}
if ($LaneDelta) {
    if (!$PromptTaps) { throw '-LaneDelta requires -PromptTaps' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/lane108/spec150.exe' }
}
if ($PromptTaps) {
    if (!$GroupDelta) { throw '-PromptTaps requires -GroupDelta' }
    if (!$Build -and !$Candidate) { $Candidate = 'build/taps105/spec150.exe' }
}
if ($PrefillSelect) {
    $ScorePanel = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/select103/spec150.exe' }
}
if ($QuadIndex) {
    $ScorePanel = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/quad99/spec150.exe' }
}
if ($PackNorm -and !$Build -and !$Candidate) { $Candidate = 'build/norm89/spec150.exe' }
if ($Q6Blocks -and !$Build -and !$Candidate) { $Candidate = 'build/blocks87/spec150.exe' }
if (($LeanReserve -or $QuadGate) -and !$Build -and !$Candidate) { $Candidate = 'build/quad85/spec150.exe' }
if ($CompactDown -and !$Build -and !$Candidate) { $Candidate = 'build/compact82/spec150.exe' }
if ($FoldQ8 -and !$Build -and !$Candidate) { $Candidate = 'build/fold78/spec150.exe' }
if ($DrainSweep -and !$Build -and !$Candidate) { $Candidate = 'build/drain76/spec150.exe' }
if (($SixChunks -or $RetirePrefill) -and !$Build -and !$Candidate) { $Candidate = 'build/six74/spec150.exe' }
if ($FusedPanel -and !$FourChunks) { throw '-FusedPanel requires -FourChunks' }
if ($FusedPanel -and !$Build -and !$Candidate) { $Candidate = 'build/fusion71/spec150.exe' }
if ($Q8Pairs -and !$ZipQ8) { throw '-Q8Pairs requires -ZipQ8' }
if ($Q8Pairs -and !$Build -and !$Candidate) { $Candidate = 'build/loads70/spec150.exe' }
if ($FourChunks -and !$RouteWindow) { throw '-FourChunks requires -RouteWindow' }
if ($FourChunks -and !$Build -and !$Candidate) { $Candidate = 'build/route69/spec150.exe' }
$needsBudget = $HostOverlap -or $MinFreeVramMiB -or $MinFreeRamMiB
if ($needsBudget -and !$Build -and !$Candidate) { $Candidate = 'build/host68/spec150.exe' }
if ($EightHeads -and !$Build -and !$Candidate) { $Candidate = 'build/split67/spec150.exe' }
if ($GroupDelta -and !$Build -and !$Candidate) { $Candidate = 'build/delta66/spec150.exe' }
if ($RouteWindow -and !$Build -and !$Candidate) { $Candidate = 'build/window65/spec150.exe' }
if ($PairRoutes -and !$Build -and !$Candidate) { $Candidate = 'build/routes64/spec150.exe' }
if (($ResidualQ8 -or $NarrowQ8) -and !$Build -and !$Candidate) { $Candidate = 'build/q8tiles63/spec150.exe' }
if ($TailSkip -and !$Build -and !$Candidate) { $Candidate = 'build/tails62/spec150.exe' }
if ($ZipDown -and !$Build -and !$Candidate) { $Candidate = 'build/lanes61/spec150.exe' }
if ($ZipQ8 -and !$Build -and !$Candidate) { $Candidate = 'build/zip60/spec150.exe' }
if (($WideQ4 -or $DrawWeight) -and !$Build -and !$Candidate) { $Candidate = 'build/wide59/spec150.exe' }
if ($ShapeQ8 -and !$Build -and !$Candidate) { $Candidate = 'build/shape58/spec150.exe' }
if (($PackMix -or $PackOutput -or $WarpCombine) -and !$Build -and !$Candidate) { $Candidate = 'build/pack57/spec150.exe' }
if ($SplitPages -and !$Build -and !$Candidate) { $Candidate = 'build/split54/spec150.exe' }
if (($ShortGate -or $VectorGate) -and !$Build -and !$Candidate) { $Candidate = 'build/packs53/spec150.exe' }
if ($PrimeGraphs -and !$Build -and !$Candidate) { $Candidate = 'build/early52/spec150.exe' }
if ($DirectJournal -and !$Build -and !$Candidate) { $Candidate = 'build/live51/spec150.exe' }
if (($QueueReplay -or $LaneSelector) -and !$Build -and !$Candidate) { $Candidate = 'build/live50/spec150.exe' }
if ($MixRows -and !$Build -and !$Candidate) { $Candidate = 'build/live48/spec150.exe' }
if ($PleRows -and !$Build -and !$Candidate) { $Candidate = 'build/batch47/spec150.exe' }
if ($RotateState -or $FutureKV) {
    if (!$ColdGate) { $ColdSeparate = $true }
    if (!$Build -and !$Candidate) { $Candidate = 'build/live46/spec150.exe' }
}
if ($CodeVocab -or $SourceRanks) {
    if (!$ColdGate) { $ColdSeparate = $true }
    if (!$Build -and !$Candidate) { $Candidate = 'build/source45/spec150.exe' }
}
if ($ColdGate -or $ColdSeparate) {
    if ($ColdGate -and $ColdSeparate) { throw 'Choose one cold gate schedule' }
    $RoutePanel = $PanelDown = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live44/spec150.exe' }
}
if ($RoutePanel -or $PanelDown) {
    $ScorePanel = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live43/spec150.exe' }
}
if ($ScorePanel) {
    $RowQ8 = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live42/spec150.exe' }
}
if ($RowQ8) {
    $TileHead = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live41/spec150.exe' }
}
if ($TileHead) {
    $ShiftGate = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live40/spec150.exe' }
}
if ($ShiftGate) {
    $GroupThree = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live39/spec150.exe' }
}
if ($GroupThree) {
    $TileNorm = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live38/spec150.exe' }
}
if ($TileNorm -or $RowAging) {
    $FinishGate = $FinishPanel = $true
    if (!$Build -and !$Candidate) {
        $Candidate = if ($TileNorm) { 'build/live37/spec150.exe' } else { 'build/live34/spec150.exe' }
    }
}
if ($FinishGate -or $FinishPanel) {
    $FinishDown = $TensorWindow = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live33/spec150.exe' }
}
if ($FinishDown -or $TensorWindow) {
    $SignedDown = $SignedHead = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live32/spec150.exe' }
}
if ($SignedDown -or $SignedHead) {
    $DraftTiles = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live30/spec150.exe' }
}
if ($DraftTiles) {
    if ($ShareHead) { throw 'Draft tiles require the dedicated draft head' }
    $BiasGate = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live29/spec150.exe' }
}
if ($BiasGate) {
    $LaneMixer = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live28/spec150.exe' }
}
if ($LaneMixer) {
    $MultiRow = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/live27/spec150.exe' }
}
if ($ShareHead) {
    $MultiRow = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/head26/spec150.exe' }
}
if ($MultiRow) {
    $Pages = $InterleaveGate = $PromptExperts = $true
    if (!$Build -and !$Candidate) { $Candidate = 'build/verified25/spec150.exe' }
}
if ($Pages) {
    # Reproduce the eight-session comparison with a single candidate and frozen histories.
    $Frozen = $GroupDraft = $KnownInput = $WindowKV = $HostSix = $SplitFill = $true
    $DraftWorkspace = $ByteGate = $JointPanels = $StaticQ8 = $SingleGate = $PageFilter = $true
    if (!$WidthMs) { $WidthMs = '9.9,12.0,14.1,15.8,19.8,23.6' }
    if (!$MarginalRate) { $MarginalRate = 225 }
    if ($SkipUncertain -and !$Build -and !$Candidate) {
        $Candidate = 'build/skip24/spec150.exe'
    } elseif (($InterleaveGate -or $PromptExperts) -and !$Build -and !$Candidate -and (Test-Path -LiteralPath 'build/combined23/spec150.exe')) {
        $Candidate = 'build/combined23/spec150.exe'
    } elseif (!$InterleaveGate -and !$PromptExperts -and !$Build -and !$Candidate -and (Test-Path -LiteralPath 'build/filter22/spec150.exe')) {
        $Candidate = 'build/filter22/spec150.exe'
    }
}
# A first count freezes only the unseen sources. Measured replays need that label.
if ($Case -in 'pytest','wheels' -and $Count -and !$HistoryLabel) { $Frozen = $false }
if ($Case -in 'pytest','wheels' -and $Frozen -and !$HistoryLabel) { throw 'Specify -HistoryLabel for this held-out case' }
if ($Smoke -and $Frozen) { throw 'Use one history source' }
if ($Smoke -and $WindowKV) {throw 'Paging requires at least 150000 input tokens'}
if ($SplitFill -and !$HostSix) {throw 'Use -HostSix with -SplitFill'}
if ($StreamNarrow -and !($NarrowQ8 -and $FinishPanel -and $PackMix)) { throw 'Missing streaming prerequisites' }
$variant = if ($ReusePrefill) { 'agent192' } elseif ($ParityPrompt) { 'agent179' } elseif ($StreamNarrow -and $SignedPrompt -and $EightChunks -and !$TenChunks) { 'agent169' } elseif ($StreamNarrow -and $TenChunks) { 'agent162' } elseif ($StreamNarrow) { 'agent161' } elseif ($TenChunks) { 'agent154' } elseif ($EightChunks -and $SignedPrompt) { 'agent149' } elseif ($EightChunks -and $BoundedValues -and $PromptFilter) { 'agent148' } elseif ($EightChunks) { 'agent147' } elseif ($SignedPrompt -and $BoundedValues -and $PromptFilter) { 'agent143' } elseif ($SignedPrompt) { 'agent142' } elseif ($BoundedValues -or $PromptFilter) { 'agent137' } elseif ($QuadValues) { 'agent133' } elseif ($PairValues) { 'agent131' } elseif ($TripleGate) { 'agent121' } elseif ($InjectMixer) { 'agent117' } elseif ($FoldMixer) { 'agent114' } elseif ($FoldQ6) { 'agent112' } elseif ($LaneDelta) { 'agent108' } elseif ($PromptTaps) { 'agent105' } elseif ($PrefillSelect) { 'agent103' } elseif ($QuadIndex) { 'agent99' } elseif ($PackNorm) { 'agent89' } elseif ($Q6Blocks) { 'agent87' } elseif ($QuadGate) { 'agent85' } elseif ($CompactDown) { 'agent82' } elseif ($FoldQ8) { 'agent78' } elseif ($DrainSweep) { 'agent76' } elseif ($SixChunks -or $RetirePrefill) { 'agent74' } elseif ($FusedPanel) { 'agent71' } elseif ($Q8Pairs) { 'agent70' } elseif ($FourChunks) { 'agent69' } elseif ($needsBudget) { 'agent68' } elseif ($EightHeads) { 'agent67' } elseif ($GroupDelta) { 'agent66' } elseif ($RouteWindow) { 'agent65' } elseif ($PairRoutes) { 'agent64' } elseif ($ResidualQ8 -or $NarrowQ8) { 'agent63' } elseif ($TailSkip) { 'agent62' } elseif ($ZipDown) { 'agent61' } elseif ($ZipQ8) { 'agent60' } elseif ($WideQ4 -or $DrawWeight) { 'agent59' } elseif ($ShapeQ8) { 'agent58' } elseif ($PackMix -or $PackOutput -or $WarpCombine) { 'agent57' } elseif ($SplitPages) { 'agent54' } elseif ($ShortGate -or $VectorGate) { 'agent53' } elseif ($PrimeGraphs) { 'agent52' } elseif ($DirectJournal) { 'agent51' } elseif ($QueueReplay -or $LaneSelector) { 'agent50' } elseif ($MixRows) { 'agent48' } elseif ($PleRows) { 'agent47' } elseif ($RotateState -or $FutureKV) { 'agent46' } elseif ($CodeVocab -or $SourceRanks) { 'agent45' } elseif ($ColdGate -or $ColdSeparate) { 'agent44' } elseif ($RoutePanel -or $PanelDown) { 'agent43' } elseif ($ScorePanel) { 'agent42' } elseif ($RowQ8) { 'agent41' } elseif ($TileHead) { 'agent40' } elseif ($ShiftGate) { 'agent39' } elseif ($GroupThree) { 'agent38' } elseif ($TileNorm) { 'agent37' } elseif ($RowAging) { 'agent34' } elseif ($FinishGate -or $FinishPanel) { 'agent33' } elseif ($FinishDown -or $TensorWindow) { 'agent32' } elseif ($SignedDown -or $SignedHead) { 'agent30' } elseif ($DraftTiles) { 'agent29' } elseif ($BiasGate) { 'agent28' } elseif ($LaneMixer) { 'agent27' } elseif ($ShareHead) { 'agent26' } elseif ($MultiRow) { 'agent25' } elseif ($SkipUncertain) { 'agent24' } elseif ($InterleaveGate -or $PromptExperts) { 'agent23' } elseif ($PageFilter) { 'agent22' } elseif ($SingleGate -or $SingleOverlap) { 'agent21' } elseif ($StaticQ8) { 'agent20tiles' } elseif ($JointPanels) { 'agent20' } elseif ($ByteGate) { 'agent19' } elseif ($DraftWorkspace -or $WidthMs -or $MarginalRate) { 'agent18' } elseif ($HostSix) { 'agent17' } elseif ($GroupDraft -or $KnownInput -or $WindowKV) { 'agent16' } else { 'agent15' }
if ($Build -and $Candidate) {throw 'Choose -Build or provide an existing -Candidate executable'}
if (!$Candidate) { $Candidate = "build/$variant/spec150.exe" }
if ($Build) {
    cmd.exe /d /c "call C:\llama-cpp-src\toolchains\vs-buildtools\Common7\Tools\VsDevCmd.bat -arch=x64 && cmake -S . -B build/$variant -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build build/$variant --target spec150 host_workers sparse verify --parallel 2"
    if ($LASTEXITCODE) { throw 'Build failed' }
}
if (!(Test-Path -LiteralPath $Candidate -PathType Leaf)) {throw 'Re-run with -Build'}
if ($Case -in 'all','workday','ledger','rollout','hot') {
    python tests/tickets30.py
    if ($LASTEXITCODE) {throw 'Ticket regression'}
}
python tests/transfers_case.py
if ($LASTEXITCODE) {throw 'Transfer report regression'}
python tests/retry_case.py
if ($LASTEXITCODE) {throw 'Retry policy regression'}
python tests/cursor_case.py
if ($LASTEXITCODE) {throw 'Cursor tool regression'}
python tests/agent_sessions.py
if ($LASTEXITCODE) {throw 'Scoring regression'}
$cases = if ($Case -eq 'workday') { 'ledger','rollout','hot' } elseif ($Case -eq 'all') { 'report','async','cache','release','invoices','reopen','archive','cursor','retry','transfers','rollout','ledger','hot' } else { $Case }
$history = @{hot='agent30-hot-count';rollout='agent30-rollout-full';ledger='agent30-ledger-count';transfers='agent28-transfers-count';retry='agent28-retry-count';cursor='agent26-cursor-count';report='agent15-report-b'; async='agent15-async-a'; cache='agent15-cache-b'; release='agent18-release-count'; invoices='agent20-invoices-count'; reopen='agent22-reopen-count'; archive='agent24-archive-count'}
if ($HistoryLabel) {
    if ($Smoke -or $Case -in 'all','workday') {throw 'Select a single case to replay an explicit history'}
    if (!(Test-Path -LiteralPath "results/$HistoryLabel-inputs/manifest.json" -PathType Leaf)) {
        throw 'Requested history does not have a local manifest'
    }
    $Frozen = $true
    $history[$Case] = $HistoryLabel
}
$runs = @()
foreach ($job in $cases) {
    $run = "$variant-$job-$Tag"
    $opts = @($job,$run,'--candidate',$Candidate,'--protected-experts',"$ProtectedExperts")
    if ($AcceptFence -and $job -eq 'retry') { $opts += '--accept-fence' }
    if ($GroupDraft) { $opts += '--group-draft' }
    if ($KnownInput) { $opts += '--known-input' }
    # The long file investigation exceeds the original 15-layer plan.
    $longImport = $job -in 'invoices','reopen','archive','cursor','retry','transfers','rollout','ledger','hot' -and !$Smoke
    if ($longImport -and (!$WindowKV -or !$DraftWorkspace)) {
        Write-Output 'Using paged KV and the shared draft workspace for the long file investigation.'
    }
    if ($WindowKV -or $longImport) { $opts += '--window-kv' }
    if ($HostSix) { $opts += '--host-six' }
    if ($SplitFill) { $opts += '--split-fill' }
    if ($PageFilter) { $opts += '--page-filter' }
    if ($InterleaveGate) { $opts += '--interleave-gate' }
    if ($ShareHead) { $opts += '--share-head' }
    $opts += @('--draft-rows',"$DraftRows")
    if ($LaneMixer) { $opts += '--lane-mixer' }
    if ($BiasGate) { $opts += '--bias-gate' }
    if ($DraftTiles) { $opts += '--draft-tiles' }
    if ($SignedDown) { $opts += '--signed-down' }
    if ($SignedHead) { $opts += '--signed-head' }
    if ($FinishDown) { $opts += '--finish-down' }
    if ($TensorWindow) { $opts += '--tensor-window' }
    if ($FinishGate) { $opts += '--finish-gate' }
    if ($FinishPanel) { $opts += '--finish-panel' }
    if ($TileNorm) { $opts += '--tile-norm' }
    if ($GroupThree) { $opts += '--group-three' }
    if ($ShiftGate) { $opts += '--shift-gate' }
    if ($TileHead) { $opts += '--tile-head' }
    if ($RowQ8) { $opts += '--row-q8' }
    if ($ScorePanel) { $opts += '--score-panel' }
    if ($RoutePanel) { $opts += '--route-panel' }
    if ($PanelDown) { $opts += '--panel-down' }
    if ($ColdGate) { $opts += '--cold-gate' }
    if ($ColdSeparate) { $opts += '--cold-separate' }
    if ($CodeVocab -or $SourceRanks) { $opts += '--code-vocab' }
    if ($SourceRanks) { $opts += @('--source-ranks', $SourceRanks) }
    if ($RotateState) { $opts += '--rotate-state' }
    if ($FutureKV) { $opts += '--future-kv' }
    if ($PleRows) { $opts += '--ple-rows' }
    if ($MixRows) { $opts += '--mix-rows' }
    if ($QueueReplay) { $opts += '--queue-replay' }
    if ($LaneSelector) { $opts += '--lane-selector' }
    if ($DirectJournal) { $opts += '--direct-journal' }
    if ($PrimeGraphs) { $opts += '--prime-graphs' }
    if ($ShortGate) { $opts += '--short-gate' }
    if ($VectorGate) { $opts += '--vector-gate' }
    if ($SplitPages) { $opts += '--split-pages' }
    if ($ZipDown) { $opts += '--zip-down' }
    if ($TailSkip) { $opts += '--tail-skip' }
    if ($ResidualQ8) { $opts += '--residual-q8' }
    if ($NarrowQ8) { $opts += '--narrow-q8' }
    if ($PairRoutes) { $opts += '--pair-routes' }
    if ($RouteWindow) { $opts += '--route-window' }
    if ($FourChunks) { $opts += '--four-chunks' }
    if ($FusedPanel) { $opts += '--fused-panel' }
    if ($RetirePrefill) { $opts += '--retire-prefill' }
    if ($SixChunks) { $opts += '--six-chunks' }
    if ($DrainSweep) { $opts += '--drain-sweep' }
    if ($FoldQ8) { $opts += '--fold-q8' }
    if ($CompactDown) { $opts += '--compact-down' }
    if ($LeanReserve) { $opts += '--lean-reserve' }
    if ($QuadGate) { $opts += '--quad-gate' }
    if ($Q6Blocks) { $opts += '--q6-blocks' }
    if ($PackNorm) { $opts += '--pack-norm' }
    if ($QuadIndex) { $opts += '--quad-index' }
    if ($PrefillSelect) { $opts += '--prefill-select' }
    if ($PromptTaps) { $opts += '--prompt-taps' }
    if ($LaneDelta) { $opts += '--lane-delta' }
    if ($FoldQ6) { $opts += '--fold-q6' }
    if ($FoldMixer) { $opts += '--fold-mixer' }
    if ($InjectMixer) { $opts += '--inject-mixer' }
    if ($PairValues) { $opts += '--pair-values' }
    if ($EightChunks) { $opts += '--eight-chunks' }
    if ($StreamNarrow) { $opts += '--stream-narrow' }
    if ($TenChunks) { $opts += '--ten-chunks' }
    if ($ReusePrefill) { $opts += '--reuse-prefill' }
    if ($ParityPrompt) { $opts += '--parity-prompt' }
    if ($SignedPrompt) { $opts += '--signed-prompt' }
    if ($BoundedValues) { $opts += '--bounded-values' }
    if ($PromptFilter) { $opts += '--prompt-filter' }
    if ($QuadValues) { $opts += '--quad-values' }
    if ($TripleGate) { $opts += '--triple-gate' }
    if ($Q8Pairs) { $opts += '--q8-pairs' }
    if ($GroupDelta) { $opts += '--group-delta' }
    if ($EightHeads) { $opts += '--eight-heads' }
    if ($HostOverlap) { $opts += '--host-overlap' }
    $opts += @('--host-workers', "$HostWorkers")
    if ($MinFreeVramMiB) { $opts += @('--min-free-vram-mib', "$MinFreeVramMiB") }
    if ($MinFreeRamMiB) { $opts += @('--min-free-ram-mib', "$MinFreeRamMiB") }
    if ($ZipQ8) { $opts += '--zip-q8' }
    if ($WideQ4) { $opts += '--wide-q4' }
    if ($DrawWeight) { $opts += @('--draw-weight', $DrawWeight.ToString([cultureinfo]::InvariantCulture)) }
    if ($DrawTrace) { $opts += '--draw-trace' }
    if ($RouteTrace) { $opts += '--route-trace' }
    if ($ShapeQ8) { $opts += '--shape-q8' }
    if ($PackMix) { $opts += '--pack-mix' }
    if ($PackOutput) { $opts += '--pack-output' }
    if ($WarpCombine) { $opts += '--warp-combine' }
    if ($RowAging) { $opts += '--row-aging' }
    if ($MultiRow) { $opts += '--multi-row' }
    if ($SkipUncertain) { $opts += '--skip-uncertain' }
    if ($PromptExperts) { $opts += '--prompt-experts' }
    if ($SingleGate) { $opts += '--single-gate' }
    if ($SingleOverlap) { $opts += '--single-overlap' }
    if ($StaticQ8) { $opts += '--static-q8' }
    if ($JointPanels) { $opts += '--joint-panels' }
    if ($ByteGate) { $opts += '--byte-gate' }
    if ($DraftWorkspace -or $longImport) { $opts += '--draft-workspace' }
    if ($WidthMs) { $opts += @('--width-ms',$WidthMs) }
    if ($MarginalRate) { $opts += @('--marginal-rate',"$MarginalRate") }
    if ($Count) { $opts += '--count' }
    if ($Smoke) { $opts += '--smoke' }
    if ($Frozen -and ($job -notin "cursor","retry","transfers","rollout","ledger","hot" -or (Test-Path "results/$($history[$job])-inputs/manifest.json"))) { $opts += @('--history',$history[$job]) }
    python tools/agent15.py @opts
    if ($LASTEXITCODE) {throw "Failed run $run"}
    $runs += $run
}
if (!$Count) {
    $dashboard = if ($Case -in 'pytest','wheels') { "$variant-$Case-$Tag.html" } else { "$variant-$Tag.html" }
    python tools/agent_dashboard.py --output $dashboard @runs
    if ($LASTEXITCODE) {throw 'Report validation failed'}
    Write-Output (Join-Path $PWD "results/$dashboard")
}
