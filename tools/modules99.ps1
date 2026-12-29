param([Parameter(Mandatory)][string]$Label)
$ErrorActionPreference = 'Stop'
$dest = "results/v99-loaded-$Label.json"
$record = "results/$Label/identity.json"
$expected = (Import-Csv benchmarks/v58-artifacts.csv).file[-5..-1]
$deadline = (Get-Date).AddMinutes(4)
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $record) {
        $meta = Get-Content -Raw -LiteralPath $record | ConvertFrom-Json
        if ($meta.pid) {
            $live = Get-Process -Id $meta.pid
            if ($live.Path -ne (Resolve-Path $meta.args[0]).Path) { throw "Wrong process for $Label" }
            $found = @($live.Modules | Where-Object { $_.ModuleName -in $expected } | Sort-Object ModuleName)
            if ($found.Count -eq $expected.Count) {
                if (Compare-Object $expected $found.ModuleName) { throw 'Unexpected CUDA modules' }
                $found.FileName | ConvertTo-Json | Out-File -FilePath $dest -NoClobber -Encoding utf8
                return
            }
        }
    }
    Start-Sleep -Milliseconds 500
}
throw "No CUDA module snapshot for $Label"
