param([Parameter(Mandatory)][string]$Tag,[switch]$Fusion,[switch]$Compute,[switch]$Optimized,[switch]$Specialized,[switch]$Fast150,[switch]$ExpertCounters,[switch]$MixerCounters,[switch]$VectorCounters,[switch]$BatchCounters,[switch]$StripeCounters,[string]$Preset="tools/fast150.args")
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$base="profiles/$Tag"
$ns='C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.1.3\target-windows-x64\nsys.exe'
if(Test-Path "$base.log"){throw "choose another tag"}
nvidia-smi > "$base-before.txt"
if(Get-Process -Name qwen,kvfifo,v2-*,v3-*,v4-*,attention,batches,relocate,mixer,experts,fast,blockcost,proposal,llama*,ninfer*,strata,ollama,ncu,nsys -ErrorAction SilentlyContinue){throw 'busy'}
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
if($Compute -or $ExpertCounters -or $MixerCounters -or $VectorCounters -or $BatchCounters -or $StripeCounters) {
    $mode=if($StripeCounters){'stripes'}elseif($VectorCounters){'vector'}else{'profile'}
    $program=if($BatchCounters){'build/batches.exe'}elseif($MixerCounters -or $VectorCounters){'build/mixer.exe'}elseif($ExpertCounters){'build/experts.exe'}else{'build/fast.exe'}
    $launches=if($StripeCounters -or $MixerCounters -or $BatchCounters -or $VectorCounters){2}elseif($ExpertCounters){4}else{1}
    Get-FileHash $program | ConvertTo-Json > "$base.hash"
    ncu --profile-from-start off -c $launches --section SpeedOfLight --section MemoryWorkloadAnalysis --section Occupancy --section WarpStateStats --section LaunchStats --section SourceCounters -o $base $program $mode *> "$base.log"
    if($LASTEXITCODE){throw 'compute'}
    ncu -i "$base.ncu-rep" --page details > "$base-stat.txt"
} else {
    Get-FileHash build/qwen.exe | ConvertTo-Json > "$base.hash"
    $q=(Get-Content results/code150-fast/identity.json -Raw|ConvertFrom-Json).args[-1]
    $opts=@('--ctx','150512','--occupied','150000','--chunk','512','--graph','--reuse','--stage','--grouped','--warp-select','--argmax','--gather','--anchor','-1','--tokens','132','--sample','--seed','16','--prompt',$q,'--bench-load','results/prefix-150000.bin','--pack','--expert-matrix','--sweep','--resident','--block-select','--compact-sample','--profile','--profile-start','124')
    if($Fast150) {
        $opts[5]='256'
        $opts[$opts.IndexOf('--tokens')+1]='350'
        $opts[$opts.IndexOf('--profile-start')+1]='336'
        $opts=$opts | Where-Object { $_ -notin @('--pack','--expert-matrix','--sweep','--resident','--block-select','--compact-sample') }
        $opts+=@(Get-Content -LiteralPath $Preset)
        $Fusion=$false
    } elseif($Optimized -or $Specialized){
        $opts[5]='256'
        $opts+=@('--direct-k','--cache-decay','0.999','--tile-kv','--wide','--overlap')
        $Fusion=$true
    }
    if($Specialized -and !$Fast150){$opts+=@('--reg-select','--pipeline','--graph-io','--specialize','--combine-up','--pack-head')}
    if($Fusion){$opts+=@('--fuse-hc','--fuse-experts')}
    $opts | ConvertTo-Json > "$base-args.json"
    & $ns profile -t cuda,nvtx --sample=none --cpuctxsw=none --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $base build/qwen.exe @opts *> "$base.log"
    if($LASTEXITCODE){throw 'systems'}
    & $ns stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_sum "$base.nsys-rep" *> "$base-stat.txt"
    if($LASTEXITCODE){throw 'stats'}
    python tools/trace.py "$base.sqlite" > "$base-summary.txt"
    if($LASTEXITCODE){throw 'trace'}
}
nvidia-smi > "$base-after.txt"