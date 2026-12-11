# Runs the project's Python with whatever arguments follow -Name, and writes a
# copy of everything it prints to outputs\logs\<name>.log.
#
# The log is what makes a long run reviewable: you can open it while the run is
# still going, and it survives closing the terminal.

param(
    [Parameter(Mandatory = $true)][string]$Name,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest
)

$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$logDir = Join-Path $root "outputs\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "$Name.log"

$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "No .venv yet. Run the task '1: Set up environment' first." -ForegroundColor Red
    exit 1
}

$header = "=== $Name === started $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
Set-Content -Path $log -Value $header -Encoding utf8
Write-Host $header -ForegroundColor DarkGray

$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
# Tee-Object writes UTF-16 on Windows PowerShell, which makes the log awkward
# to read anywhere else, so each line is written out explicitly instead.
& $python @Rest 2>&1 | ForEach-Object {
    $line = $_.ToString()
    Write-Host $line
    Add-Content -Path $log -Value $line -Encoding utf8
}
$code = $LASTEXITCODE

$footer = "=== $Name === finished $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') with exit code $code ==="
Add-Content -Path $log -Value $footer -Encoding utf8
if ($code -eq 0) {
    Write-Host $footer -ForegroundColor Green
} else {
    Write-Host $footer -ForegroundColor Red
}
Write-Host "Full log: $log" -ForegroundColor DarkGray
exit $code
