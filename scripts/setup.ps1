# Creates the single Python environment that runs the whole experiment.
#
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
#
# Finds a usable Python itself. 3.11 is preferred because that is what the
# thesis reports (Table 4.3) and what torch 2.2.2 supports; 3.10 works
# identically. On 3.12 or newer, torch 2.2.2 has no wheels, so current
# versions are installed instead and the script says so.

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
Write-Host "Project root: $root" -ForegroundColor Cyan

$logDir = Join-Path $root "outputs\logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
try { Start-Transcript -Path (Join-Path $logDir "setup.log") -Force | Out-Null } catch { }

function Test-Python {
    param([string]$exe, [string[]]$prefix)
    try {
        $args = @()
        if ($prefix) { $args += $prefix }
        $args += @("-c", "import sys;print('%d.%d' % sys.version_info[:2])")
        $out = & $exe @args 2>$null
        if ($LASTEXITCODE -eq 0 -and $out -match '^\d+\.\d+$') { return $out.Trim() }
    } catch { }
    return $null
}

# Candidates, best first. 3.11 and 3.10 give the exact versions in Table 4.3.
$candidates = @(
    @{ exe = "py";      prefix = @("-3.11") },
    @{ exe = "py";      prefix = @("-3.10") },
    @{ exe = "py";      prefix = @("-3.12") },
    @{ exe = "py";      prefix = @("-3.13") },
    @{ exe = "python";  prefix = @() },
    @{ exe = "python3"; prefix = @() },
    @{ exe = "py";      prefix = @("-3") }
)

Write-Host "`nLooking for a usable Python..." -ForegroundColor Cyan
$found = @()
foreach ($c in $candidates) {
    $v = Test-Python -exe $c.exe -prefix $c.prefix
    if ($v) {
        $label = ($c.exe + " " + ($c.prefix -join " ")).Trim()
        Write-Host ("  {0,-12} -> Python {1}" -f $label, $v)
        $found += @{ exe = $c.exe; prefix = $c.prefix; version = $v; label = $label }
    }
}

if ($found.Count -eq 0) {
    Write-Host "`nNo Python installation was found." -ForegroundColor Red
    Write-Host "Install Python 3.11 from https://www.python.org/downloads/release/python-3119/"
    Write-Host 'During setup tick "Add python.exe to PATH", then run this again.'
    exit 1
}

# Prefer 3.11, then 3.10, then the newest thing available.
$pick = $found | Where-Object { $_.version -eq "3.11" } | Select-Object -First 1
if (-not $pick) { $pick = $found | Where-Object { $_.version -eq "3.10" } | Select-Object -First 1 }
if (-not $pick) { $pick = $found | Sort-Object { [version]$_.version } -Descending | Select-Object -First 1 }

$pinned = ($pick.version -eq "3.11" -or $pick.version -eq "3.10")
Write-Host ("`nUsing {0} (Python {1})" -f $pick.label, $pick.version) -ForegroundColor Green
if (-not $pinned) {
    Write-Host "Note: torch 2.2.2 has no wheels for Python $($pick.version), so current" -ForegroundColor Yellow
    Write-Host "versions will be installed, including numpy 2.x. Results are" -ForegroundColor Yellow
    Write-Host "unaffected, but the versions" -ForegroundColor Yellow
    Write-Host "in Table 4.3 of the thesis will need updating to match." -ForegroundColor Yellow
}

# If a previous run already installed the stack, keep it. Rebuilding from
# scratch re-downloads about 2 GB for no reason. -Fresh forces a rebuild.
$reuse = $false
if (Test-Path ".venv\Scripts\python.exe") {
    $probe = "import torch, torchvision, facenet_pytorch, simple_lama_inpainting, cv2, skimage, sklearn, pandas"
    & ".venv\Scripts\python.exe" -c $probe 2>$null
    if ($LASTEXITCODE -eq 0) {
        $reuse = $true
        Write-Host "`nAn existing .venv already has the full stack. Reusing it." -ForegroundColor Green
        Write-Host "Delete the .venv folder if you ever want a clean rebuild." -ForegroundColor DarkGray
    } else {
        Write-Host "`nThe existing .venv is incomplete. Rebuilding it." -ForegroundColor Yellow
        Remove-Item -Recurse -Force ".venv"
    }
} elseif (Test-Path ".venv") {
    Write-Host "`nRemoving a broken .venv" -ForegroundColor Yellow
    Remove-Item -Recurse -Force ".venv"
}

if (-not $reuse) {

Write-Host "`nCreating .venv" -ForegroundColor Cyan
$venvArgs = @()
if ($pick.prefix) { $venvArgs += $pick.prefix }
$venvArgs += @("-m", "venv", ".venv")
& $pick.exe @venvArgs
if (-not (Test-Path ".venv\Scripts\python.exe")) { throw "venv creation failed" }

$python = ".venv\Scripts\python.exe"
& $python -m pip install --upgrade pip setuptools wheel --quiet

Write-Host "Installing the verification stack (downloads torch, about 2 GB)" -ForegroundColor Cyan
if ($pinned) {
    & $python -m pip install `
        "torch==2.2.2" "torchvision==0.17.2" "facenet-pytorch==2.6.0" `
        "numpy==1.26.4" "Pillow==10.2.0" "opencv-python==4.11.0.86" `
        "scikit-image>=0.22,<0.25" "scikit-learn>=1.3,<1.6" `
        "pandas>=2.0,<3.0" "tqdm>=4.66,<5.0"
} else {
    # facenet-pytorch 2.6.0 pins numpy<2, Pillow<10.3 and torch<2.3. None of
    # those have wheels for this Python, and its own code uses only numpy APIs
    # that still exist in 2.x, so it is installed without dependency
    # resolution and the real dependencies are installed alongside.
    & $python -m pip install `
        "torch" "torchvision" "numpy" "Pillow" "opencv-python" `
        "scikit-image" "scikit-learn" "pandas" "tqdm" "requests"
    if ($LASTEXITCODE -ne 0) { throw "pip install failed for the verification stack" }
    & $python -m pip install --no-deps "facenet-pytorch==2.6.0"
}
if ($LASTEXITCODE -ne 0) { throw "pip install failed for the verification stack" }

Write-Host "`nInstalling LaMa" -ForegroundColor Cyan
# simple-lama-inpainting depends on fire, whose older releases have no wheel
# and fail to build, so a version that does is installed first.
& $python -m pip install "fire>=0.6"
& $python -m pip install --no-deps "simple-lama-inpainting==0.1.2"
if ($LASTEXITCODE -ne 0) { throw "pip install failed for simple-lama-inpainting" }

}

$python = ".venv\Scripts\python.exe"

Write-Host "`nInstalling the project (so 'python -m fyp_ums.cli' works)" -ForegroundColor Cyan
& $python -m pip install -e . --no-deps
if ($LASTEXITCODE -ne 0) {
    # An editable install is only a path entry. If pip refuses it (a
    # requires-python mismatch on a very new interpreter, for example), write
    # the path entry directly, which is what the editable install would have
    # produced anyway.
    Write-Host "pip refused the editable install; adding the source path directly." -ForegroundColor Yellow
    $sitePackages = & $python -c "import sysconfig;print(sysconfig.get_paths()['purelib'])"
    Set-Content -Path (Join-Path $sitePackages "fyp_ums.pth") -Value (Join-Path $root "src")
}

& $python -c "import fyp_ums" 2>$null
if ($LASTEXITCODE -ne 0) { throw "the project still does not import" }

Write-Host "`nEnvironment ready." -ForegroundColor Green
& $python scripts\check_environment.py

try { Stop-Transcript | Out-Null } catch { }
