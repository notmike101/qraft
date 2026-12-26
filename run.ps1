param([string]$Task='build',[Parameter(ValueFromRemainingArguments=$true)][string[]]$Options)
$ErrorActionPreference='Stop'
Set-Location $PSScriptRoot
if($Task -eq 'build'){
    cmd.exe /d /c 'call C:\llama-cpp-src\toolchains\vs-buildtools\Common7\Tools\VsDevCmd.bat -arch=x64 && where cl && where nvcc && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON && cmake --build build && ctest --test-dir build --output-on-failure'
}else{
    nvidia-smi --query-gpu=name,memory.free,clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current,power.limit --format=csv
    nvidia-smi --query-compute-apps=pid,process_name --format=csv
    if ($Task -in @('fast150','phase150','joint150','square150','page150','warp150','scatter150','paired150','stripes150')) {
        if ([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000) {throw 'GPU busy'}
        $busy = Get-Process -Name qwen,kvfifo,v2-*,v3-*,v4-*,attention,batches,relocate,mixer,experts,fast,llama*,ninfer*,strata,ollama,ncu,nsys,blockcost,proposal -ErrorAction SilentlyContinue
        if ($busy) {throw "Another local inference or profiling process is active $($busy.ProcessName)"}
        $tuned = @('--ctx','150512','--chunk','256','--tokens','512','--sample','--graph',
                   '--reuse','--stage','--grouped','--warp-select','--argmax','--gather',
                   '--seed','16')
        if ($Task -eq 'stripes150') { $tuned += @('--anchor','-1') }
        $tuned += @(Get-Content -LiteralPath "$PSScriptRoot\tools\$Task.args")
        & '.\build\qwen.exe' @tuned @Options
    } else {
        & ".\build\$Task.exe" @Options
    }
}
exit $LASTEXITCODE