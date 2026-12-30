param([Parameter(Mandatory)][string]$Label, [ValidateSet(99,103,105,108,112,114,117,121,131,133,137,142,143,147,148,149,154,161,162,169,179,192,201,209,210,218,219,220,221,222,223)][int]$Version=99)
$ErrorActionPreference = 'Stop'
$dest = "results/v$Version-loaded-$Label.json"
$record = "results/$Label/identity.json"
$expected = (Import-Csv benchmarks/v58-artifacts.csv).file[-5..-1]
$deadline = (Get-Date).AddMinutes(4)
while ((Get-Date) -lt $deadline) {
    if (Test-Path -LiteralPath $record) {
        # The launcher may still be writing the initial identity.
        try { $meta = Get-Content -Raw -LiteralPath $record | ConvertFrom-Json }
        catch {
            Start-Sleep -Milliseconds 500
            continue
        }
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
