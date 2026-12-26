if(Get-Process -Name qwen,v2-*,v3-*,v4-*,v5-*,v6-*,v7-*,spec150,verify_matrix,attention,batches,relocate,experts,fast,mixer,llama*,ninfer*,strata,ollama,ncu,nsys,blockcost,proposal -ErrorAction SilentlyContinue){throw 'busy'}
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
$ns='C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$base="profiles/v18-six"
$binary="build/width18/blockcost.exe"
Get-FileHash $binary |ConvertTo-Json|Set-Content "$base.hash" -Encoding utf8
& $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $base $binary --mid-widths-profile *> "$base.log"
if ($LASTEXITCODE) {throw "profile failed"}
& $ns export --type sqlite -o "$base.sqlite" "$base.nsys-rep" *> "$base-export.log"
python tools/trace_groups.py v18-six | Tee-Object -FilePath "$base-trace.txt"
ncu --profile-from-start off -k 'regex:panelQ8' -c 2 --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section WarpStateStats --section LaunchStats --section SourceCounters -o profiles/v18-panels $binary --mid-widths-profile *> profiles/v18-panels.log
if ($LASTEXITCODE) {throw "compute failed"}
ncu -i profiles/v18-panels.ncu-rep --page details > profiles/v18-panels.txt
