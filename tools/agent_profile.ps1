# Diagnostic short replay only. Do not mix profiler results into timing summaries.
param([Parameter(Mandatory)][ValidatePattern('^[a-zA-Z0-9_-]+$')][string]$Tag,[switch]$Uncertain)
$ErrorActionPreference = "Stop"
Set-Location "$PSScriptRoot\.."
$base = "profiles/$Tag"
$exe = "build/v4-$Tag.exe"
if ((Test-Path $exe) -or (Test-Path "$base.*")) { throw "Choose another profile name" }
if(Get-Process -Name qwen,v2-*,v3-*,v4-*,v5-*,v6-*,v7-*,spec150,verify_matrix,attention,batches,relocate,experts,fast,mixer,llama*,ninfer*,strata,ollama,ncu,nsys,blockcost,proposal -ErrorAction SilentlyContinue){throw 'busy'}
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
$ns = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$candidate=if ($Uncertain) {"build/skip24/spec150.exe"} else {"build/agent15/spec150.exe"}
python tools/agent15.py cache $Tag --smoke --count --candidate $candidate
if ($LASTEXITCODE) { throw "profile fixture" }
$flags = (python -c "import sys; sys.path.insert(0,'tools'); from agent15 import FLAGS; print(' '.join(FLAGS))").Split(' ')
if ($LASTEXITCODE) { throw "preset" }
if ($Uncertain) {
    $flags += @('--group-draft','--host-six','--split-fill','--draft-workspace','--byte-gate','--joint-panels',
                '--static-q8','--single-gate','--page-filter','--interleave-gate','--prompt-experts',
                '--skip-uncertain','--width-ms','9.9,12.0,14.1,15.8,19.8,23.6','--marginal-rate','225')
}
Copy-Item $candidate $exe
Get-FileHash $exe | ConvertTo-Json | Set-Content "$base.hash" -Encoding utf8
& $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $base $exe @flags --agent-session "results/$Tag-inputs" --profile --runs 1 --max-new 192 *> "$base.log"
if ($LASTEXITCODE) {throw "profile"}
& $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
if ($LASTEXITCODE) {throw "export"}
python tools/trace_groups.py $Tag | Tee-Object -FilePath "$base-trace.txt"
if ($LASTEXITCODE) {throw "trace"}
