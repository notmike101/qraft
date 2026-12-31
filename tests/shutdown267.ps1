# Read-only post-check for the recorded run. No listener, worker or generation.
param([Parameter(Mandatory)][string]$Run, [Parameter(Mandatory)][string]$OutputFile)
$ErrorActionPreference = 'Stop'
if (Test-Path -LiteralPath $OutputFile) { throw 'Choose a fresh output file' }
$data = Get-Content -LiteralPath $Run -Raw | ConvertFrom-Json
if ($data.host -ne '127.0.0.1' -or $data.port -lt 1024 -or $data.port -gt 65535) { throw 'Expected local test port' }
$ids = @([int]$data.worker_pid, [int]$data.client_pid)
$checks = @"
import json, socket, sys, time
rows = []
for timeout in (2, 8):
    with socket.socket() as s:
        s.settimeout(timeout)
        t = time.perf_counter()
        status = s.connect_ex(('127.0.0.1', int(sys.argv[1])))
        rows.append(dict(timeout_s=timeout, connect_ex=status, elapsed_s=time.perf_counter()-t))
print(json.dumps(rows))
"@ | python - $data.port
if ($LASTEXITCODE) { throw 'Socket check failed' }
$report = [ordered]@{
    checked_utc = [DateTime]::UtcNow.ToString('o')
    run_sha256 = (Get-FileHash -LiteralPath $Run).Hash.ToLowerInvariant()
    host = $data.host
    port = $data.port
    probes = @($checks | ConvertFrom-Json)
    listeners = @(Get-NetTCPConnection -State Listen | Where-Object {
        $_.LocalPort -eq $data.port -or $_.OwningProcess -in $ids
    }).Count
    surviving_test_processes = @(Get-Process -Id $ids -ErrorAction SilentlyContinue).Count
    qraft_workers = @(Get-Process -Name qraft_worker -ErrorAction SilentlyContinue).Count
}
$report | ConvertTo-Json -Depth 5 | Out-File -FilePath $OutputFile -Encoding utf8NoBOM -NoClobber
if ($report.probes[-1].connect_ex -ne 10061 -or $report.listeners -or
    $report.surviving_test_processes -or $report.qraft_workers) { throw 'Shutdown unconfirmed' }
