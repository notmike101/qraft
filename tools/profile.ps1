param([ValidateSet('startup','warm','compute','expert','tensor')][string]$Mode='warm',[string]$Tag='native')
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$ns='C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
$base="profiles/$Tag-$Mode"
nvidia-smi > "$base-gpu.txt"
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
$exe=if($Mode -in 'tensor','expert'){'build/roof.exe'}else{'build/qwen.exe'}
Get-FileHash $exe | ConvertTo-Json > "$base.hash"
if($Mode -in 'expert','tensor'){
    $filter=if($Mode -eq 'tensor'){@('--profile-from-start','off')}else{@('--kernel-name-base','demangled','-k','regex:gemv.*12.*')}
    ncu @filter -c 1 --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section WarpStateStats --section LaunchStats --section SourceCounters --metrics sm__inst_executed_pipe_tensor_op_hmma.sum -o $base build/roof.exe $Mode *> "$base.log"
    if($LASTEXITCODE){throw 'ncu failure'}
    ncu -i "$base.ncu-rep" --page details > "$base-stat.txt"
}elseif($Mode -eq 'compute'){
    ncu --kernel-name-base demangled -k 'regex:gemv.*' -s 2 -c 1 --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section WarpStateStats --section LaunchStats --section SourceCounters -o $base build/qwen.exe --legacy-sampling --tokens 1 --chunk 36 --host 2 *> "$base.log"
    if($LASTEXITCODE){throw "ncu failure"}
    ncu -i "$base.ncu-rep" --page details > "$base-stat.txt"
}else{
    $opts=@()
    if($Mode -eq 'warm'){$opts=@('--capture-range=cudaProfilerApi','--capture-range-end=stop')}
    & $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node @opts -o $base build/qwen.exe --profile --tokens 8 --chunk 36 --host 1 *> "$base.log"
    if($LASTEXITCODE){throw "profile failure"}
    & $ns stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum "$base.nsys-rep" *> "$base-stat.txt"
    python -c "import sqlite3;db=sqlite3.connect('$base.sqlite');n=db.execute('select count(*) from CUPTI_ACTIVITY_KIND_KERNEL').fetchone()[0];print(n);assert n; assert db.execute('select value from META_DATA_CAPTURE where name=?',('PROCESS_0:COMMAND',)).fetchone()[0]=='build/qwen.exe'"
}
