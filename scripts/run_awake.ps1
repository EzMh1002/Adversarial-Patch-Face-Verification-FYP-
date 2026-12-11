# Same as run_logged.ps1, but tells Windows not to put the computer to sleep
# while the run is going, so that no stage is paused and the processing times
# are not inflated. The request ends automatically when this process exits.
# (The screen may still turn off; that does not affect the run.)

param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)

Add-Type -Namespace Win32 -Name Power -MemberDefinition @'
[System.Runtime.InteropServices.DllImport("kernel32.dll")]
public static extern uint SetThreadExecutionState(uint esFlags);
'@
# ES_CONTINUOUS (0x80000000) | ES_SYSTEM_REQUIRED (0x00000001)
[void][Win32.Power]::SetThreadExecutionState([uint32]2147483649)
Write-Host "Sleep is blocked for the duration of this run." -ForegroundColor DarkGray

& (Join-Path $PSScriptRoot "run_logged.ps1") -Name $Name @Rest
