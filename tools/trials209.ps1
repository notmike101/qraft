# One independent fresh process per step. Step 0 prints the order only.
param([ValidateRange(0,8)][int]$Step=0,[switch]$Cooling,[switch]$Combined,[switch]$Mix,[switch]$Staged)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot\.."
$oldClock = $env:QRAFT_CLOCK_LOG
$oldExe = $env:QWEN_EXE
try {
    if (([int]$Cooling.IsPresent+[int]$Combined.IsPresent+[int]$Mix.IsPresent+[int]$Staged.IsPresent) -gt 1) { throw 'Select a single study' }
    $module,$version,$count = if ($Staged) { 'trials220',220,8 } elseif ($Mix) { 'trials219',219,8 } elseif ($Combined) { 'trials218',218,8 } elseif ($Cooling) { 'cooling210',210,4 } else { 'trials209',209,8 }
    $runs = python -c "import sys,json;sys.path.insert(0,'tools');from $module import RUNS;print(json.dumps(RUNS))" | ConvertFrom-Json
    if ($LASTEXITCODE -or $runs.Count -ne $count -or $Step -gt $count) { throw 'Missing plan' }
    if (!$Step) {
        foreach ($i in 0..($count-1)) { Write-Output "$($i+1) $($runs[$i][0])" }
        return
    }
    $label,$agent,$on = $runs[$Step-1]
    if ((Test-Path "results/$label") -or (Test-Path "results/$label-*") -or (Test-Path "build/v4-$label.exe") -or
        (Test-Path "results/v$version-loaded-$label.json")) { throw "Already used $label" }
    $exe = if ($Staged) { 'build/staged220/spec150.exe' } elseif ($Combined -or $Mix) { 'build/combined218/spec150.exe' } else { 'build/paired209/spec150.exe' }
    $build = if ($Staged) { 220 } elseif ($Combined -or $Mix) { 218 } else { 209 }
    python -c "import sys;sys.path.insert(0,'tools');import isa$build as isa,session$(if($Mix){219}else{$build}) as session;assert __debug__ and isa.digest(isa.NATIVE.read_bytes())==isa.BINARY;isa.check();session.check()"
    if ($LASTEXITCODE) { throw 'Invalid diagnostic or build' }
    $files = Import-Csv benchmarks/v58-artifacts.csv
    $manifest = Get-Content -Raw "results/v$version-files.json" | ConvertFrom-Json
    if ($manifest.Count -ne $files.Count) { throw 'Missing artifact records' }
    for ($i=0;$i -lt $files.Count;$i++) {
        if ($manifest[$i].Hash -ne $files[$i].sha256 -or (Split-Path $manifest[$i].Path -Leaf) -ne $files[$i].file) {
            throw 'Wrong frozen files'
        }
    }
    if ($agent) {
        $ref = (Get-Content -Raw results/agent147-cache-eight147/identity.json | ConvertFrom-Json).args
        $first = [array]::IndexOf($ref,'--group-draft')
        if ($first -lt 0) { throw 'Missing v147 options' }
        $opts = $ref[$first..($ref.Count-1)]
    } else {
        $ref = (Get-Content -Raw results/v147-eight147/identity.json | ConvertFrom-Json).args
        if ($ref[3] -ne '--fresh') { throw 'Missing fixed prompt' }
        $opts = $ref[1..3]+$ref[5..($ref.Count-1)]
    }
    if ($opts -notcontains '--eight-chunks') { throw 'Unexpected control' }
    if ($on -and $Combined) { $opts += '--lane-delta','--lane-delta-64' }
    if ($on -and ($Mix -or $Staged)) {
        $opts += '--lane-delta','--lane-delta-64','--stream-narrow','--reuse-prefill','--bounded-values','--prompt-filter'
        if ($Staged) { $opts += '--stage-draft' }
    } elseif ($on) { $opts += '--paired-experts','both' }
    if ($Cooling) {
        python tools/cooling210.py prepare $label
        if ($LASTEXITCODE) { throw 'Idle check failed' }
    }
    if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 16*1MB) { throw 'Insufficient RAM' }
    python -c "import sys;sys.path.insert(0,'tools');from session59 import idle;idle()"
    if ($LASTEXITCODE -or (Get-Process qraft_worker,nsys,ncu,compute-sanitizer -ErrorAction SilentlyContinue) -or
        [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) -gt 5) { throw 'GPU busy' }
    $env:QRAFT_CLOCK_LOG='1'
    $env:QWEN_EXE=(Resolve-Path $exe).Path
    $observer = Start-ThreadJob -ArgumentList $PWD.Path,$label,$version -ScriptBlock {
        param($root,$name,$trial)
        Set-Location -LiteralPath $root
        .\tools\modules99.ps1 -Label $name -Version $trial
    }
    try {
        if ($agent) {
            python tools/agent15.py cache $label --candidate $exe --history agent57-cache-packed @(
                '--draft-rows','26624','--source-ranks','benchmarks/python314.ids','--protected-experts','0'
            ) @opts
        } else {
            python tools/spec150.py $label @opts
        }
        if ($LASTEXITCODE) { throw "Failed request $label" }
        Receive-Job $observer -Wait -ErrorAction Stop
        if ($observer.State -ne 'Completed') { throw "Missing module snapshot for $label" }
    } finally {
        Remove-Job $observer -Force
    }
    python "tools/$module.py" $label
    if ($LASTEXITCODE) { throw "Invalid request $label" }
} finally {
    $env:QRAFT_CLOCK_LOG = $oldClock
    $env:QWEN_EXE = $oldExe
    Pop-Location
}
