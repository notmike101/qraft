# One empty-state process per step. No service, prompt cache or preloaded model.
param([ValidateRange(0,36)][int]$Step=0,[switch]$Tail,[switch]$Join)
$study = @()
if ($Tail -and $Join) { throw 'Select one study' }
if ($Tail) { $study += '--tail' }
if ($Join) { $study += '--join' }
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot\.."
$oldClock = $env:QRAFT_CLOCK_LOG
$oldExe = $env:QWEN_EXE
try {
    if (!$Step) {
        python tools/qualify.py @study order
        if ($LASTEXITCODE) { throw 'Invalid plan' }
        return
    }
    $run = python tools/qualify.py @study plan $Step | ConvertFrom-Json
    if ($LASTEXITCODE -or !$run.cmd) { throw "Cannot launch step $Step" }
    $label = $run.label
    $version = $run.version
    $cmd = $run.cmd
    if (Test-Path "results/v$version-loaded-$label.json") { throw "Module snapshot exists for $label" }
    $files = Import-Csv benchmarks/v58-artifacts.csv
    $manifest = Get-Content -Raw "results/v$version-files.json" | ConvertFrom-Json
    if ($manifest.Count -ne 11 -or $manifest.Count -ne $files.Count) { throw 'Missing artifact records' }
    for ($i=0;$i -lt $files.Count;$i++) {
        $file = Get-Item -LiteralPath $manifest[$i].Path
        if ($manifest[$i].Hash -ne $files[$i].sha256 -or $file.Name -ne $files[$i].file -or
            $file.LastWriteTimeUtc.Ticks.ToString() -ne $manifest[$i].Ticks -or $file.Length -ne $manifest[$i].Bytes) {
            throw 'Frozen file changed'
        }
    }
    if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 16*1MB) { throw 'Insufficient RAM' }
    python -c "import sys;sys.path.insert(0,'tools');from session59 import idle;idle()"
    if ($LASTEXITCODE -or (Get-Process qraft_worker,nsys,ncu,compute-sanitizer,spec150 -ErrorAction SilentlyContinue) -or
        [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) -gt 5) { throw 'GPU busy' }
    $env:QRAFT_CLOCK_LOG='1'
    $env:QWEN_EXE=(Resolve-Path $run.exe).Path
    $observer = Start-ThreadJob -ArgumentList $PWD.Path,$label,$version -ScriptBlock {
        param($root,$name,$trial)
        Set-Location -LiteralPath $root
        .\tools\modules99.ps1 -Label $name -Version $trial
    }
    try {
        python @cmd
        if ($LASTEXITCODE) { throw "Request failed $label" }
        Receive-Job $observer -Wait -ErrorAction Stop
        if ($observer.State -ne 'Completed') { throw "Missing module snapshot for $label" }
    } finally {
        Remove-Job $observer -Force
    }
    python tools/qualify.py @study audit $Step
    if ($LASTEXITCODE) { throw "Audit failed $label" }
} finally {
    $env:QRAFT_CLOCK_LOG = $oldClock
    $env:QWEN_EXE = $oldExe
    Pop-Location
}
