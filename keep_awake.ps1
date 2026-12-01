# Blocks idle sleep while a long job runs (an explicit Sleep from the Start menu still wins).
# Usage: powershell -WindowStyle Hidden -File keep_awake.ps1 -Log logs\loc650_s1.txt -Hours 12
# Stops when the log contains ALL_DONE or after -Hours.
param([string]$Log, [double]$Hours = 12)
Add-Type -Name P -Namespace W -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint f);'
$end = (Get-Date).AddHours($Hours)
while ((Get-Date) -lt $end) {
    [void][W.P]::SetThreadExecutionState(0x80000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    if ($Log -and (Test-Path $Log) -and (Select-String -Path $Log -Pattern 'ALL_DONE' -Quiet)) { break }
    Start-Sleep -Seconds 60
}
[void][W.P]::SetThreadExecutionState(0x80000000)
