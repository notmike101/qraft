param([ValidateSet('test','pair','branch','draft','batch','short','long','reference','matrix','corpus','improved','peers','all')][string]$Phase='test')
Set-Location "$PSScriptRoot\.."
$ErrorActionPreference='Stop'
$question='First give the registry key for module violet as a Python comment. Then implement a Python function merge_intervals(pairs) for unsorted closed intervals. Merge touching endpoints. Do not mutate the input. Include five asserts, covering empty and nested cases. Output only code, no explanations.'
function Invoke-Cell([string]$Label,[string[]]$Params){
    if(Test-Path "results/$Label"){
        $identity=Get-Content "results/$Label/identity.json" -Raw | ConvertFrom-Json
        if($identity.code -eq 0){Write-Output "Retaining $Label";return}
        throw "Incomplete results/$Label, preserve for inspection before retry"
    }
    python tools/bench.py $Label @Params
    if($LASTEXITCODE){throw "Failed $Label"}
    python tools/summarize.py
    if($LASTEXITCODE){throw "Incomplete counters $Label"}
}
if($Phase -in 'test','all'){
    nvidia-smi > results/test-gpu.txt
    if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
    & .\build\verify.exe
    if($LASTEXITCODE){throw 'verification test'}
    & .\build\sparse.exe *> results/sparse.txt
    if($LASTEXITCODE){throw 'attention test'}
    & .\build\roof.exe *> results/roof.txt
    if($LASTEXITCODE){throw 'roofline test'}
    Invoke-Cell 'sanity' @('--chunk','36','--reuse','--argmax','--graph','--runs','2')
}
if($Phase -in 'pair','all'){
    foreach($mode in 'graph','argmax','mapped','reuse','grouped','stage'){
        $opts=@('--pair',$mode,'--runs','8','--host','2')
        if($mode -ne 'graph'){$opts+='--graph'}
        if($mode -ne 'reuse'){$opts+='--reuse'}
        if($mode -in 'grouped','stage','reuse'){
            $opts+=@('--occupied','256','--chunk','256','--tokens','16','--prompt',$question)
            if($mode -ne 'stage'){$opts+='--stage'}
        }else{$opts+=@('--chunk','36')}
        Invoke-Cell "pair-$mode" $opts
    }
}
if($Phase -in 'branch','all'){
    foreach($mode in 'gpu','cpu','mtp'){
        $key="branch-$mode"
        $opts=@('--ctx','2304','--occupied','2147','--chunk','256','--anchor','2053','--branch-test','--runs','5','--tokens','16','--graph','--reuse','--stage','--prompt',$question,'--dump',"results/$key/logits")
        if($mode -eq 'cpu'){$opts+='--cpu-cache'}
        if($mode -eq 'mtp'){$opts+=@('--mtp','2')}
        Invoke-Cell $key $opts
    }
}
if($Phase -in 'draft','all'){
    foreach($mode in 'off','embedded','q8'){
        $opts=@('--graph','--chunk','36','--runs','5','--sample','--host','3','--tokens','64')
        if($mode -ne 'off'){$opts+=@('--mtp','2')}
        if($mode -eq 'q8'){$opts+='--q8-draft'}
        Invoke-Cell "draft-$mode" $opts
    }
}
if($Phase -in 'peers','all'){
    $peers=@('Reply with only the digits 439.','Write a Python function that triples an integer. No commentary.','Give the first six prime numbers in increasing order on one line.')
    $settings=@('--chunk','36','--graph','--reuse','--host','2','--tokens','48')
    $mixed=$settings+@('--streams','4','--runs','2')
    for($i=0;$i -lt 3;$i++){
        Invoke-Cell "peer-$i" ($settings+@('--prompt',$peers[$i]))
        $mixed+=@('--peer',$peers[$i])
    }
    Invoke-Cell 'mixed-4' $mixed
}
if($Phase -in 'batch','all'){
    foreach($streams in 1,2,4){
        Invoke-Cell "batch-$streams" @('--streams',"$streams",'--chunk','36','--graph','--reuse','--host','2','--runs','4')
    }
}
if($Phase -in 'short','all'){
    Invoke-Cell 'code-short' @('--graph','--reuse','--chunk','128','--tokens','512','--runs','4','--prompt','Implement a Python function merge_intervals(pairs) for unsorted closed intervals. Merge touching endpoints. Do not mutate the input. Include five asserts, covering empty and nested cases. Output only code, no explanations.')
}
if($Phase -in 'matrix','all'){
    Invoke-Cell 'code32-repeat' @('--ctx','33280','--occupied','32768','--chunk','256','--graph','--reuse','--stage','--grouped','--gather','--argmax','--warp-select','--anchor','-1','--tokens','512','--runs','4','--prompt',$question)
}
if($Phase -in 'corpus','all'){
    Invoke-Cell 'code200' @('--ctx','230512','--occupied','200000','--corpus','results/corpus.txt','--extend','230000','--anchor','199681','--chunk','512','--graph','--reuse','--stage','--tokens','512','--runs','12','--gather','--grouped','--argmax','--pair','select','--prompt','Give the registry key for module violet as a Python comment, then write a short function unique(items) to deduplicate hashable items in insertion order. Include two asserts. No explanations.')
}
if($Phase -in 'improved','all'){
    Invoke-Cell 'fast-short' @('--chunk','36','--graph','--reuse','--stage','--gather','--argmax','--runs','6')
    Invoke-Cell 'code150-fast' @('--ctx','150512','--occupied','150000','--chunk','512','--graph','--reuse','--stage','--grouped','--warp-select','--argmax','--pair','gather','--anchor','-1','--tokens','512','--runs','8','--prompt',$question)
}
if($Phase -eq 'long'){
    Invoke-Cell 'code150' @('--ctx','150512','--occupied','150000','--chunk','512','--graph','--reuse','--stage','--anchor','-1','--tokens','512','--runs','4','--prompt',$question)
}
if($Phase -eq 'reference'){& .\tools\reference.ps1}
