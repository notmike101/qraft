$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
$ref='C:\ninfer-all\runtime\llama-b12973-cuda13.5-qwen4'
$exe="$ref\llama-completion.exe"
$path=(Get-ChildItem C:\models\Qwen4-35B-A3B\UD-Q4_K_XL\*1-of*.gguf).FullName
$text="<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nWrite a Python function to square an integer. Output only code.<|im_end|>\n<|im_start|>assistant\n<think></think>"
Set-Content results/prompt.txt ($text.Replace('\n',"$([char]10)")) -Encoding ascii -NoNewline
nvidia-smi > results/ref-gpu.txt
if([int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) -lt 23000){throw 'GPU busy'}
Get-FileHash $exe,"$ref\*.dll" | ConvertTo-Json > results/ref-hashes.json
& $exe -m $path -c 1024 -ngl 38 -ot 'per_layer_token_embd=CPU' -no-cnv -n 32 --temp 0 --seed 17 -f results/prompt.txt --verbose-prompt --no-display-prompt -co off > results/ref.out 2> results/ref.log
exit $LASTEXITCODE
