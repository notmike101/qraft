# Run one new diagnostic or a single ordered step in the four-turn review comparison.
param([switch]$Capture, [ValidateRange(0,5)][int]$Step=0)
$ErrorActionPreference='Stop'
if (!$Capture) { throw 'Supply -Capture to run the selected step' }
$oldClock = $env:QRAFT_CLOCK_LOG
Push-Location "$PSScriptRoot\.."
try {
    $tags = 'intersect126','audit128','age128','keep128','keep128b','age128b'
    $tag = $tags[$Step]
    $label = "agent117-cache-$tag"
    $version = if ($Step) {128} else {121}
    $exe = if ($Step) {'build/aging128/spec150.exe'} else {'build/gate121/spec150.exe'}
    if ($Step -gt 1) {
        $env:QRAFT_CLOCK_LOG='1'
        python tools/trials128.py ($Step-1)
        if ($LASTEXITCODE) { throw 'Check previous steps' }
    }
    if ((Test-Path "results/$label*") -or (Test-Path "build/v4-$label.exe")) { throw 'Preserve prior runs' }
    if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 16*1MB) { throw 'Free RAM below 16 GiB' }
    python -c "import sys;sys.path.insert(0,'tools');from isa$version import NATIVE,BINARY,check;from opening58 import digest;from session59 import idle;assert __debug__ and digest(NATIVE.read_bytes())==BINARY;check();idle()"
    if ($LASTEXITCODE) { throw 'Verify the binary and GPU availability' }
    $common = @{
        Case='cache'; Candidate=$exe; SourceRanks='benchmarks/python314.ids'
        DraftRows=26624; WidthMs='8,9.25,11.25,13,15.5,17.75'; MarginalRate=250
        RotateState=$true; FutureKV=$true; PleRows=$true; MixRows=$true
        QueueReplay=$true; LaneSelector=$true; DirectJournal=$true; PrimeGraphs=$true
        ShortGate=$true; VectorGate=$true; SplitPages=$true; PackMix=$true
        PackOutput=$true; WarpCombine=$true; Frozen=$true
        HistoryLabel='agent57-cache-packed'; ProtectedExperts=0; ShapeQ8=$true
        WideQ4=$true; DrawWeight=0.5; ZipQ8=$true; ZipDown=$true; TailSkip=$true
        ResidualQ8=$true; NarrowQ8=$true; PairRoutes=$true; RouteWindow=$true
        GroupDelta=$true; HostOverlap=$true; FourChunks=$true; FusedPanel=$true; RetirePrefill=$true; SixChunks=$true; DrainSweep=$true; CompactDown=$true; LeanReserve=$true; QuadGate=$true
        PackNorm=$true; PromptTaps=$true; FoldMixer=$true; InjectMixer=$true
        DrawTrace=($Step -lt 2); RouteTrace=($Step -lt 2); RowAging=($Step -in 1,2,5)
    }
    .\tools\bench-agent.ps1 @common -Tag $tag
    if ($LASTEXITCODE) { throw 'Diagnostic capture failed' }
} finally {
    $env:QRAFT_CLOCK_LOG = $oldClock
    Pop-Location
}
