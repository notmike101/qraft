param(
    [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Label,
    [Parameter(Mandatory)][string]$Candidate,
    [ValidatePattern('^[a-z0-9-]+$')][string]$Arm = 'v54-split',
    [ValidateRange(0,5)][int]$Reply = 1
)
$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
if (Get-Process qwen,v2-*,v3-*,v4-*,spec150,blockcost,branch_pairs,llama*,ninfer*,strata,ollama,ncu,nsys -ErrorAction SilentlyContinue) {
    throw 'GPU workload detected'
}
if ([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000) { throw 'GPU busy' }
$ns = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$base = "profiles/$Label"
$binary = "build/v4-$Label.exe"
if ((Test-Path "$base.*") -or (Test-Path $binary)) { throw 'choose new tag' }
$id = Get-Content "results/$Arm/identity.json" -Raw | ConvertFrom-Json
if ($id.code -ne 0 -or (Get-FileHash $id.args[0]).Hash -ne $id.sha256) { throw 'check reference executable' }
$opts = $id.args[1..($id.args.Count-1)]
if ('--fresh' -in $opts -or '--agent-session' -in $opts -or '--runs' -in $opts -or '--profile' -in $opts) {
    throw 'expected a six-reply saved prefix control'
}
# Retain the entire command line, including the warm-up replies and draft table size.
$opts += @('--profile', '--profile-reply', "$Reply", '--runs', "$($Reply + 1)")
Copy-Item -LiteralPath $Candidate -Destination $binary
Get-FileHash $binary | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
$opts | ConvertTo-Json | Set-Content "$base.args" -Encoding utf8
& $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $base $binary @opts > "$base.out" 2> "$base.log"
if ($LASTEXITCODE) { throw 'trace failed' }
if (!(Select-String -Path "$base.out" -SimpleMatch "Capture range ended in the application.")) { throw 'missing complete reply' }
& $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
if ($LASTEXITCODE) { throw 'export failed' }
python tools/trace_groups.py $Label | Tee-Object "$base-trace.txt"
exit $LASTEXITCODE
