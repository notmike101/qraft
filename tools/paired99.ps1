# No launch without an explicit step. Preserve completed runs and partial evidence.
param([ValidateRange(0,8)][int]$Step = 0, [ValidateSet(99,103,105,108,112,114,117,121,131,133,137,142,143,147,148,149,154,161,162,169,179,192)][int]$Version = 99)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
$oldClock = $env:QRAFT_CLOCK_LOG
$oldExe = $env:QWEN_EXE
try {
    $folder, $flag, $switchName = switch ($Version) {
        99  { 'quad99', '--quad-index', 'QuadIndex' }
        103 { 'select103', '--prefill-select', 'PrefillSelect' }
        105 { 'taps105', '--prompt-taps', 'PromptTaps' }
        108 { 'lane108', '--lane-delta', 'LaneDelta' }
        112 { 'fold112', '--fold-q6', 'FoldQ6' }
        114 { 'mix114', '--fold-mixer', 'FoldMixer' }
        192 { 'split192', '--reuse-prefill', 'ReusePrefill' }
        179 { 'parity179', '--parity-prompt', 'ParityPrompt' }
        169 { 'stream161', '--signed-prompt', 'SignedPrompt' }
        162 { 'stream161', '--ten-chunks', 'TenChunks' }
        161 { 'stream161', '--stream-narrow', 'StreamNarrow' }
        154 { 'ten154', '--ten-chunks', 'TenChunks' }
        149 { 'eight147', '--signed-prompt', 'SignedPrompt' }
        148 { 'eight147', '--bounded-values', 'BoundedValues' }
        147 { 'eight147', '--eight-chunks', 'EightChunks' }
        143 { 'signed142', '--signed-prompt', 'SignedPrompt' }
        142 { 'signed142', '--signed-prompt', 'SignedPrompt' }
        137 { 'bound137', '--bounded-values', 'BoundedValues' }
        133 { 'quads133', '--quad-values', 'QuadValues' }
        131 { 'pairs131', '--pair-values', 'PairValues' }
        121 { 'gate121', '--triple-gate', 'TripleGate' }
        117 { 'inject117', '--inject-mixer', 'InjectMixer' }
    }
    $flags = @($flag)
    if ($Version -eq 143) { $flags += '--bounded-values' }
    if ($Version -in 137,143,148) { $flags += '--prompt-filter' }
    $identityVersion = if ($Version -eq 143) { 142 } elseif ($Version -in 148,149) { 147 } elseif ($Version -in 162,169) { 161 } else { $Version }
    $exe = "build/$folder/spec150.exe"
    $plan = python -c "import sys,json;sys.path.insert(0,'tools');from trials$Version import RUNS;print(json.dumps(RUNS))"
    if ($LASTEXITCODE) { throw 'Cannot read the trial order' }
    $runs = $plan | ConvertFrom-Json
    if (!$Step) {
        for ($i = 0; $i -lt $runs.Count; $i++) {
            $label = $runs[$i][0]
            [pscustomobject]@{Step=$i+1; Label=$label; Flag=($flags -join ' '); Enabled=$runs[$i][2]; Existing=(Test-Path "results/$label")}
        }
        return
    }
    $label, $agent, $on = $runs[$Step-1]
    if ((Test-Path "results/$label") -or (Test-Path "results/$label-inputs") -or (Test-Path "build/v4-$label.exe")) {
        throw "Existing artifacts for $label. Preserve and inspect them before proceeding."
    }
    for ($i = 0; $i -lt $Step-1; $i++) {
        python "tools/trials$Version.py" $runs[$i][0]
        if ($LASTEXITCODE) { throw "Earlier step $($i+1) did not validate" }
    }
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
    }
    $env:QRAFT_CLOCK_LOG='1'
    $env:QWEN_EXE = (Resolve-Path $common.Candidate).Path
    $opts = @(Get-Content benchmarks/v69-fixed.args) + '--four-chunks' + '--fused-panel' + '--retire-prefill' + '--six-chunks'
    $opts += '--drain-sweep'
    $opts += '--compact-down'
    $opts += '--lean-reserve'
    $opts += '--quad-gate'
    $opts += '--pack-norm'
    $common.PackNorm=$true
    if ($Version -in 108,112,114,117,121,131,133,137,142,143,147,148,149,154,161,162,169,179,192) {
        $opts += '--prompt-taps'
        $common.PromptTaps=$true
    }
    if ($Version -in 117,121,131,133,137,142,143,147,148,149,154,161,162,169,179,192) {
        $opts += '--fold-mixer'
        $common.FoldMixer=$true
    }
    if ($Version -in 121,131,133,137,142,143,147,148,149,154,161,162,169,179,192) {
        $opts += '--inject-mixer'
        $common.InjectMixer=$true
    }
    if ($Version -in 133,137,142,143,147,148,149,154,161,162,169,179,192) {
        $opts += '--pair-values'
        $common.PairValues=$true
    }
    if ($Version -in 148,149,154,161,162,169,179,192) {
        $opts += '--eight-chunks'
        $common.EightChunks=$true
    }
    if ($Version -in 162,169) {
        $opts += '--stream-narrow'
        $common.StreamNarrow=$true
    }
    if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 16*1MB) { throw 'Free RAM below 16 GiB' }
    if (Get-Process -Name nsys,ncu,compute-sanitizer,score_strip,span_q8,capture_index -ErrorAction SilentlyContinue) {
        throw 'Finish profiling first'
    }
    python -c "import sys;sys.path.insert(0,'tools');from isa$identityVersion import NATIVE,BINARY,check;from opening58 import digest;from session59 import idle;assert __debug__ and digest(NATIVE.read_bytes())==BINARY;check();idle()"
    if ($LASTEXITCODE) { throw 'Check candidate identity and GPU availability' }
    # Hash the archived paths once per series. Each process must also prove which DLLs it loaded.
    $manifest = "results/v$Version-files.json"
    $original = Get-Content -Raw results/v89-files.json | ConvertFrom-Json
    $expected = Import-Csv benchmarks/v58-artifacts.csv
    if ($original.Count -ne $expected.Count) { throw 'Invalid input count' }
    if (!(Test-Path $manifest)) {
        $checked = foreach ($i in 0..($expected.Count-1)) {
            $item = Get-FileHash -LiteralPath $original[$i].Path
            if ((Split-Path $item.Path -Leaf) -ne $expected[$i].file -or $item.Hash -ne $expected[$i].sha256) {
                throw "Changed artifact $($expected[$i].file)"
            }
            $item
        }
        $checked | ConvertTo-Json | Out-File -FilePath $manifest -NoClobber -Encoding utf8
    }
    $observer = Start-ThreadJob -ArgumentList $PWD.Path,$label,$Version -ScriptBlock {
        param($root,$name,$series)
        Set-Location -LiteralPath $root
        .\tools\modules99.ps1 -Label $name -Version $series
    }
    try {
        if ($agent) {
            $tag = $label.Split('-')[-1]
            $common[$switchName]=$on
            if ($Version -eq 143) { $common.BoundedValues=$on }
            if ($Version -in 137,143,148) { $common.PromptFilter=$on }
            .\tools\bench-agent.ps1 @common -Tag $tag
        } else {
            if ($on) { $opts += $flags }
            python tools/spec150.py $label @opts
        }
        if ($LASTEXITCODE) { throw "Run failed for $label" }
        Receive-Job -Job $observer -Wait -ErrorAction Stop
        if ($observer.State -ne 'Completed') { throw "Module capture failed for $label" }
    } finally {
        Remove-Job -Job $observer -Force
    }
    python "tools/trials$Version.py" $label
    if ($LASTEXITCODE) { throw "Validation failed for $label" }
} finally {
    $env:QRAFT_CLOCK_LOG = $oldClock
    $env:QWEN_EXE = $oldExe
    Pop-Location
}