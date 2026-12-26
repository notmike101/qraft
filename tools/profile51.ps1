# Profile first-use graph setup for one six-width reply.
param([ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Arm='v51-journal',
      [ValidatePattern('^[A-Za-z0-9_-]+$')][string]$Label='v51-first',
      [switch]$NoDeviceEvents)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
if (Get-Process -Name qwen,v4-*,spec150,blockcost,nsys,ncu,llama*,ollama*,strata*,ninfer* -ErrorAction SilentlyContinue) { throw 'GPU experiment active' }
if ([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000) { throw 'GPU busy' }
$ns = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$base = "profiles/$Label"
$binary = "build/v4-$Label.exe"
if ((Test-Path "$base.*") -or (Test-Path $binary)) { throw 'choose new tag' }
$id = Get-Content "results/$Arm/identity.json" -Raw | ConvertFrom-Json
if ($id.code -ne 0 -or (Get-FileHash $id.args[0]).Hash -ne $id.sha256) { throw 'check executable' }
$opts = @($id.args | Select-Object -Skip 1)
if ($opts -contains '--fresh' -or $opts -notcontains '--direct-journal' -or $opts -contains '--runs') {
    throw 'expected a restored 150K direct journal run'
}
Copy-Item $id.args[0] $binary
Get-FileHash $binary | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
$opts += @('--launch-clock', '--runs', '1')
$opts | ConvertTo-Json | Set-Content "$base.args" -Encoding utf8
# Optional event collection for setup diagnostics. CUDA runtime
# records, graph activity, NVTX ranges and page moves are still mandatory.
$traceOptions = @()
if ($NoDeviceEvents) { $traceOptions += '--cuda-event-trace=false' }
& $ns profile -t cuda,nvtx @traceOptions --sample=none --cpuctxsw=none --cuda-graph-trace=graph -o $base $binary @opts > "$base.out" 2> "$base.log"
if ($LASTEXITCODE -or !(Test-Path "$base.nsys-rep") -or !(Get-Item "$base.nsys-rep").Length) { throw 'trace failed' }
& $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
if ($LASTEXITCODE) { throw 'export failed' }
Write-Output "Graph capture saved in $base.sqlite"
