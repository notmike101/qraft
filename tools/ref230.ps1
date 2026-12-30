# Windows MSVC. Build only the fixture driver. Load the prebuilt reference via its C API.
param([string]$Runtime='C:\ninfer-all\runtime\llama-b12973-cuda13.5-qwen4',
      [string]$Source="$Runtime\plus20\llama.cpp-59b716523f1ba73be12a9f0f51eb4c072b7fa523",
      [string]$ModelRoot='C:\models\Qraft-v35\e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda',
      [ValidateSet('256','1024','2048')][string]$Batch='256',
      [ValidateSet('tokens','review','handoff','fixed','bound')][string]$Mode='tokens',
      [string]$Label="ref230-$Mode")
$ErrorActionPreference='Stop'
Set-Location "$PSScriptRoot\.."
if ($Label -notmatch '^[a-zA-Z0-9_-]+$') { throw 'label' }
$dest="results/$Label"
if (Test-Path $dest) { throw 'use a fresh output label' }
$quant=if ($Mode -eq 'bound') {'UD-Q5_K_XL'} else {'UD-Q4_K_XL'}
$model=(Get-ChildItem "$ModelRoot/$quant/*00001-of*.gguf").FullName
if (!$model) { throw 'missing model' }
$cache=if ($Mode -eq 'bound') {'results/q233-cache-a'} else {'results/q225-cache-a'}
$run=if ($Mode -eq 'fixed') {'results/q225-fixed-a'} else {$cache}
cl /nologo /std:c++17 /EHsc /O2 /utf-8 /I "$Source\include" /I "$Source\ggml\include" /Fo:build\ref230.obj /Fe:build\ref230.exe tests\ref230.cpp
if ($LASTEXITCODE) { throw 'compile' }
python -c "import sys;sys.path.insert(0,'tools');from session59 import idle;idle()"
if ($LASTEXITCODE) { throw 'GPU busy' }
New-Item -ItemType Directory -Path $dest|Out-Null
build/ref230.exe $Runtime $model "$cache-inputs" $run $Mode $dest $Batch *> "$dest/log.txt"
if ($LASTEXITCODE) { throw "reference failed, see $dest/log.txt" }
