param(
    [ValidatePattern('^[a-z0-9-]+$')][string]$Label='v17-split-trace',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Build='bank17',
    [ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$SixBuild='six17'
)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
if(Get-Process -Name qwen,v2-*,v3-*,v4-*,v5-*,v6-*,v7-*,spec150,verify_matrix,attention,batches,relocate,experts,fast,mixer,llama*,ninfer*,strata,ollama,ncu,nsys,blockcost,proposal -ErrorAction SilentlyContinue){throw 'busy'}
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
$ns='C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
# Match the 32K draft-only diagnostic in v14-serving. Target is always full.
$base="profiles/$Label"
$binary="build/v4-$Label.exe"
if ((Test-Path "$base.*") -or (Test-Path $binary)) {throw 'choose new tag'}
Copy-Item "build/$Build/spec150.exe" $binary
Get-FileHash $binary |ConvertTo-Json |Set-Content "$base.hash" -Encoding utf8
& $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $base $binary --vocab 32768 --adaptive --split-attn --vector-head --phase --rank --fuse-hc --overlap-qsa --overlap-replay --graph-commit --prompt-vocab --quad --calibrated --router --route-codes --scalar-fast --panels --fast-attn --hc-vec --host-workers 8 --host-load --host-pack --float-matrices --expert-keep 96 --expert-prefix 0.001 --mask-routes --dual-gate --batch-q8 --graph-list --queue-commit --group-draft --host-six --split-fill --runs 1 --profile *> "$base.log"
if($LASTEXITCODE){Get-Content "$base.log" -Tail 6;throw 'Systems'}
& $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
if($LASTEXITCODE){throw 'export'}
python tools/trace_groups.py $Label | Tee-Object -FilePath "$base-trace.txt"
if($LASTEXITCODE){throw 'trace'}

# Profile both grouped Q6 layouts outside the live inference process.
ncu --profile-from-start off -k 'regex:matrixExpert' -c 4 --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section WarpStateStats --section LaunchStats --section SourceCounters -o "$base-six" "build/$SixBuild/six.exe" profile *> "$base-six.log"
if($LASTEXITCODE){throw 'Compute'}
ncu -i "$base-six.ncu-rep" --page details > "$base-six.txt"
if($LASTEXITCODE){throw 'details'}
