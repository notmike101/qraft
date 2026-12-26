# Replay the opening request only. Full-process capture includes all fresh sweeps.
param(
    [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Label,
    [Parameter(Mandatory)][ValidatePattern('^[a-z0-9-]+$')][string]$Arm,
    [string]$Nsight = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
)
$ErrorActionPreference = 'Stop'
Set-Location "$PSScriptRoot\.."
if (Get-Process qwen,v2-*,v3-*,v4-*,spec150,blockcost,proposal,llama*,ninfer*,strata,ollama,ncu,nsys,'LM Studio' -ErrorAction SilentlyContinue) {
    throw 'GPU workload detected'
}
$gpuApps = nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
if ($gpuApps -match '(llama|ollama|strata|ninfer|vllm|python|LM Studio|spec150|qwen\.exe)') { throw 'busy GPU' }
if ([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000) { throw 'GPU busy' }
$base = "profiles/$Label"
$binary = "build/v4-$Label.exe"
if ((Test-Path "$base.*") -or (Test-Path $binary)) { throw 'choose new label' }
if (!(Test-Path -LiteralPath $Nsight)) { throw 'missing Nsight Systems' }
$id = Get-Content "results/$Arm/identity.json" -Raw | ConvertFrom-Json
if ($id.code -ne 0 -or (Get-FileHash -LiteralPath $id.args[0]).Hash -ne $id.sha256) { throw 'control identity' }
$opts = $id.args[1..($id.args.Count-1)]
$index = [array]::IndexOf($opts, '--runs')
$session = [array]::IndexOf($opts, '--agent-session')
if ($index -lt 0 -or $opts[$index+1] -ne '4' -or $session -lt 0 -or '--profile' -in $opts -or
    $opts[$session+1] -ne "results\$Arm-inputs" -or
    (Get-Content "results/$Arm-inputs/case.txt" -Raw).Trim() -ne 'cache') { throw 'expected four-turn cache investigation' }
$opts[$index+1] = '1'
Copy-Item -LiteralPath $id.args[0] -Destination $binary
Get-FileHash -LiteralPath $binary | ConvertTo-Json > "$base.hash"
$opts | ConvertTo-Json > "$base.args"
& $Nsight profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node -o $base $binary @opts > "$base.out" 2> "$base.log"
if ($LASTEXITCODE) { throw 'Nsight opening trace failed' }
& $Nsight export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
if ($LASTEXITCODE) { throw 'Nsight export failed' }
Write-Output "Exported $base.sqlite"
