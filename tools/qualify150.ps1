# Run from the local checkout with PowerShell 7. Keep a per-run executable
# so a subsequent rebuild cannot invalidate the saved benchmark identity.
param(
    [Parameter(Mandatory)][ValidatePattern('^v4-[A-Za-z0-9_-]+$')][string]$Label,
    [string]$Exe='build/qwen.exe',
    [switch]$SplitTiles
)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$folder="results/$Label"
$binary="build/$Label.exe"
if ((Test-Path -LiteralPath $folder) -or (Test-Path -LiteralPath $binary)) {throw 'Choose an unused label'}
if (!(Test-Path -LiteralPath $Exe -PathType Leaf)) {throw 'Build the engine first'}
$previous=$env:QWEN_EXE
try {
    [IO.File]::Copy((Resolve-Path -LiteralPath $Exe).Path,(Join-Path $PWD $binary),$false)
    $env:QWEN_EXE=$binary
    $extra = @()
    if ($SplitTiles) { $extra += '--split-tiles' }
    python tools/opt150.py $Label --preset stripes150 --narrow-list --bins --early-graph --slim @extra
    if($LASTEXITCODE){throw 'Fresh CLI benchmark failed'}
    python tests/check150.py v2-control $Label > "$folder/check.log"
    if($LASTEXITCODE){throw 'Reference mismatch'}
    python tests/kv150.py $Label > "$folder/kv.log"
    if($LASTEXITCODE){throw 'Prior, memory or counter check failed'}
    python tools/phaseclocks150.py $Label > "$folder/phaseclocks.txt"
    if($LASTEXITCODE){throw 'Clock samples unavailable'}
    python tests/answers150.py $Label > "$folder/answers.log"
    if($LASTEXITCODE){throw 'Behavior checks failed to run'}
    python tests/gate150.py $Label > "$folder/gate.log"
    $result=$LASTEXITCODE
    Get-Content "$folder/kv.log" -Tail 8
    Get-Content "$folder/gate.log" -Tail 7
    if ($result -eq 2) { Write-Warning 'At least one answer was below 150 visible tokens per second.' }
    elseif($result) {throw 'Qualification failed'}
} finally {
    $env:QWEN_EXE=$previous
}
exit $result