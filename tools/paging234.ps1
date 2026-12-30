# Read-only system counters. Start before the measured request. No cache flush.
param([string]$Destination="results/paging234.csv",
      [string]$LastReport="results/q234-mail-a/agent.json")
$ErrorActionPreference="Stop"
Set-Location "$PSScriptRoot\.."
if (Test-Path $Destination) { throw 'destination exists' }
$stream=[IO.StreamWriter]::new((Join-Path (Get-Location) $Destination),$false)
try {
    $stream.WriteLine('time,reads_s,pages_in_s,disk_bytes_s')
    Get-Counter -Counter '\Memory\Page Reads/sec','\Memory\Pages Input/sec','\PhysicalDisk(_Total)\Disk Read Bytes/sec' -MaxSamples 1500 | ForEach-Object {
        $v=$_.CounterSamples.CookedValue
        $stream.WriteLine(($_.Timestamp.ToString('yyyy/MM/dd HH:mm:ss.fff')+','+[Math]::Round($v[0])+','+[Math]::Round($v[1])+','+[Math]::Round($v[2])))
        $stream.Flush()
        if ((Test-Path $LastReport) -or (Test-Path "$Destination.stop")) {throw "measurement finished"}
    }
} catch {
    if ($_.Exception.Message -ne "measurement finished") {throw}
} finally {
    $stream.Dispose()
}
