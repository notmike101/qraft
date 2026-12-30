# One fresh agent review. Retain incomplete starts and require a new label on failure.
param([ValidateRange(0,9)][int]$Step=0)
$ErrorActionPreference='Stop'
Push-Location "$PSScriptRoot\.."
$previous = $env:QRAFT_CLOCK_LOG
try {
    $sequence = 'blend','control','row_once','control','blend','row_once','row_once','blend','control'
    $stages = 'audit','audit','audit','a','a','a','b','b','b'
    if (!$Step) {
        foreach ($i in 0..8) { Write-Output "$($i+1) $($sequence[$i]) $($stages[$i])" }
        return
    }
    $arm = $sequence[$Step-1]
    $stage = $stages[$Step-1]
    $label = "agent201-cache-$arm-$stage"
    if ((Test-Path "results/$label") -or (Test-Path "results/$label-*") -or (Test-Path "build/v4-$label.exe") -or
        (Test-Path "results/v201-loaded-$label.json")) { throw "Already used $label" }
    $exe = 'build/phase201/spec150.exe'
    python -c "import sys;sys.path.insert(0,'tools');import isa201,live201;assert __debug__ and isa201.digest(isa201.EXE.read_bytes())==live201.BINARY;isa201.check()"
    if ($LASTEXITCODE) { throw 'Wrong build' }
    $manifest = 'results/v201-files.json'
    if (!(Test-Path $manifest)) {
        $ref = Get-Content -Raw results/v192-files.json | ConvertFrom-Json
        $files = Import-Csv benchmarks/v58-artifacts.csv
        if ($files.Count -ne $ref.Count) { throw 'Wrong reference' }
        $actual = foreach ($i in 0..($ref.Count-1)) {
            $entry = Get-FileHash -LiteralPath $ref[$i].Path
            if ($entry.Hash -ne $files[$i].sha256 -or (Split-Path $entry.Path -Leaf) -ne $files[$i].file) {
                throw 'Artifact mismatch'
            }
            $entry
        }
        $actual | ConvertTo-Json | Out-File $manifest -Encoding utf8 -NoClobber
    }
    if ($stage -ne 'audit') {
        python tools/live201.py audits
        if ($LASTEXITCODE) { throw 'Check the three diagnostic reviews first' }
    }
    $reference = (Get-Content -Raw results/agent147-cache-keep192/identity.json | ConvertFrom-Json).args
    $first = [array]::IndexOf($reference,'--group-draft')
    if ($first -lt 0) { throw 'Missing v147 options' }
    $flags = $reference[$first..($reference.Count-1)]
    if ($arm -ne 'control') { $flags += '--row-aging' }
    if ($arm -eq 'blend') { $flags += '--phase-aging' }
    if ($stage -eq 'audit') { $flags += '--draw-trace','--route-trace' }
    if ((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 16*1MB) { throw 'Insufficient RAM' }
    python -c "import sys;sys.path.insert(0,'tools');from session59 import idle;idle()"
    if ($LASTEXITCODE -or (Get-Process qraft_worker,nsys,ncu,compute-sanitizer -ErrorAction SilentlyContinue) -or
        [int](nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) -gt 5) { throw 'GPU busy' }
    $env:QRAFT_CLOCK_LOG='1'
    $observer = Start-ThreadJob -ArgumentList $PWD.Path,$label -ScriptBlock {
        param($root,$name)
        Set-Location -LiteralPath $root
        .\tools\modules99.ps1 -Label $name -Version 201
    }
    try {
        python tools/agent15.py cache $label --candidate $exe --history agent57-cache-packed @(
            '--draft-rows','26624','--source-ranks','benchmarks/python314.ids','--protected-experts','0'
        ) @flags
        if ($LASTEXITCODE) { throw "Failed review $label" }
        Receive-Job $observer -Wait -ErrorAction Stop
        if ($observer.State -ne 'Completed') { throw "Missing module snapshot for $label" }
    } finally {
        Remove-Job $observer -Force
    }
    python tools/live201.py $arm $stage
    if ($LASTEXITCODE) { throw "Invalid review $label" }
} finally {
    $env:QRAFT_CLOCK_LOG = $previous
    Pop-Location
}
