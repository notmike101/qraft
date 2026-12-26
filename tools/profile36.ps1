param([Parameter(Mandatory)][ValidateSet('off','graph','node')][string]$Mode,
      [ValidatePattern('^[a-z0-9-]+$')][string]$Arm='v36-clock')
Set-Location "$PSScriptRoot\.."
$ErrorActionPreference='Stop'
if(Get-Process -Name qwen,v2-*,v3-*,v4-*,v5-*,v6-*,v7-*,spec150,verify_matrix,attention,batches,relocate,experts,fast,mixer,llama*,ninfer*,strata,ollama,ncu,nsys,blockcost,proposal,gate_tiles,reduce_gate,draft_compare -ErrorAction SilentlyContinue){throw 'busy'}
$active=nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
if($active -match '(llama|ollama|strata|ninfer|vllm|python|LM Studio|spec150|qwen\.exe)'){throw "busy GPU"}
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
$ns='C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$base="profiles/$Arm-$Mode"
$binary="build/v4-$Arm-$Mode.exe"
if ((Test-Path "$base.*") -or (Test-Path $binary)) {throw 'choose a new arm'}
$id=Get-Content "results/$Arm/identity.json" -Raw | ConvertFrom-Json
if ($id.code -ne 0 -or (Get-FileHash $id.args[0]).Hash -ne $id.sha256) {throw 'check executable'}
Copy-Item $id.args[0] $binary
Get-FileHash $binary | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
$opts=$id.args[1..($id.args.Count-1)]
if ('--launch-clock' -notin $opts -or '--vocab' -notin $opts) {throw 'missing diagnostic flags'}
$opts[[array]::IndexOf($opts, '--vocab') + 1]='32768'
$opts += @('--runs','1')
if ($Mode -ne 'off') {$opts += '--profile'}
$opts | ConvertTo-Json | Set-Content "$base.args" -Encoding utf8
if ($Mode -eq 'off') {
    & $binary @opts > "$base.out" 2> "$base.log"
    if ($LASTEXITCODE) {throw 'untraced run failed'}
} else {
    & $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=$Mode --show-output=true --capture-range=cudaProfilerApi --capture-range-end=stop -o $base $binary @opts > "$base.out" 2> "$base.log"
    if ($LASTEXITCODE) {throw 'trace failed'}
    if (!(Test-Path "$base.nsys-rep")) {throw "capture not imported, check $base.qdstrm"}
    & $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
    if ($LASTEXITCODE) {throw 'export failed'}
}
Get-Content "$base.log" | Where-Object {$_ -match '^run=|^launch_us 0 1[2-5] '}
