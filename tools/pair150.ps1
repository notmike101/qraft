param(
    [Parameter(Mandatory)][ValidatePattern('^v4-[a-z0-9-]+$')][string]$Tag,
    [Parameter(Mandatory)][ValidateSet('vec-mixer','codes','short-keys','gather-kv')][string]$Feature,
    [string]$Binary='build/qwen.exe'
)
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
if (Test-Path "build/$Tag.exe") { throw 'Choose a new tag' }
if (!(Test-Path results/prefix-150000.bin)) { throw 'The saved prompt fixture is required' }
Copy-Item -LiteralPath $Binary -Destination "build/$Tag.exe"
$option="--$Feature"
$common=@(Get-Content tools/scatter150.args | Where-Object { $_ -ne $option })
$common+=@('--dense-scatter','--routing-prior','results/v4-codeprior/routing.bin')
$labels=@()
foreach($cell in @('a1','b1','b2','a2')){
    if(Get-Process -Name qwen,v2-*,v3-*,v4-*,attention,batches,relocate,experts,fast,mixer,llama*,ninfer*,strata,ollama,ncu,nsys,blockcost,proposal -ErrorAction SilentlyContinue){throw 'busy'}
    if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
    $flags=$common
    if($cell[0] -eq 'b') { $flags+=@($option) }
    $name="$Tag-$cell"
    $labels+=$name
    $previous=$env:QWEN_EXE
    try {
        $env:QWEN_EXE="build/$Tag.exe"
        python tools/opt150.py $name --load --chunk 256 @flags > "results/$name-status.txt"
    } finally {
        $env:QWEN_EXE=$previous
    }
    if($LASTEXITCODE){throw "benchmark $name"}
    python tests/check150.py v2-control $name > "results/$name/check.log"
    if($LASTEXITCODE){throw "comparison $name"}
}
python tools/order150.py @labels | Tee-Object "results/$Tag.txt"
if($LASTEXITCODE){throw 'paired measurement failed'}