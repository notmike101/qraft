param([switch]$Scalar,[switch]$WidthEight,[ValidatePattern('^[a-z0-9-]+$')][string]$Label='v19-reference32',
      [ValidatePattern('^[a-z0-9-]+$')][string]$Arm='v18-stage-marg',
      [ValidateRange(256,248320)][int]$DraftRows=32768)
$ErrorActionPreference='Stop'
if ($DraftRows % 256) { throw 'draft rows must be a multiple of 256' }
if ($Scalar -and $WidthEight) {throw 'choose one trace width'}
Set-Location "$PSScriptRoot\.."
if(Get-Process -Name qwen,v2-*,v3-*,v4-*,v5-*,v6-*,v7-*,spec150,verify_matrix,attention,batches,relocate,experts,fast,mixer,llama*,ninfer*,strata,ollama,ncu,nsys,blockcost,gate_tiles,proposal -ErrorAction SilentlyContinue){throw 'busy'}
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
$ns='C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$base="profiles/$Label"
$binary="build/v4-$Label.exe"
if ((Test-Path "$base.*") -or (Test-Path $binary)) {throw 'choose new tag'}
$id=Get-Content "results/$Arm/identity.json" -Raw | ConvertFrom-Json
if ($id.code -ne 0 -or (Get-FileHash $id.args[0]).Hash -ne $id.sha256) {throw "check executable"}
Copy-Item $id.args[0] $binary
Get-FileHash $binary |ConvertTo-Json |Set-Content "$base.hash" -Encoding utf8
$opts=$id.args[1..($id.args.Count-1)]
# Diagnostic only. Trace buffers require headroom. Keep the full target.
$index = [array]::IndexOf($opts, '--vocab')
if ($index -lt 0) { throw 'expected an explicit proposal table size' }
$opts[$index + 1] = "$DraftRows"
if ($Scalar -or $WidthEight) {
    $costIndex=[array]::IndexOf($opts,'--width-ms')
    if ($costIndex -lt 0) { throw 'fixed-width trace requires explicit width prices' }
    # Keep the intermediate-width paths available for graph setup. Make a
    # single width win regardless of draft confidence in the captured range.
    $opts[$costIndex+1] = if ($WidthEight) { '1000,0,1000,0,1000,1' } else { '9.9,0,1000,0,1000,0' }
}
$opts | ConvertTo-Json | Set-Content "$base.args" -Encoding utf8
& $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $base $binary @opts --profile --runs 1 > "$base.out" 2> "$base.log"
if ($LASTEXITCODE) {throw 'trace failed'}
& $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
if ($LASTEXITCODE) {throw 'export failed'}
python tools/trace_groups.py $Label |Tee-Object "$base-trace.txt"
exit $LASTEXITCODE
