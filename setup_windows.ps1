$ErrorActionPreference = "Stop"

# Works both via "-File setup_windows.ps1" and "irm ... | iex" (no $PSScriptRoot dependency)
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$RepoUrl = "https://github.com/wooseoklee91-dot/book-ocr-studio.git"
$ZipUrl = "https://github.com/wooseoklee91-dot/book-ocr-studio/archive/refs/heads/main.zip"
$InstallDir = Join-Path $env:LOCALAPPDATA "BookOCRStudio"

function Write-Step([string]$Msg) {
    Write-Host ""
    Write-Host ">>> $Msg" -ForegroundColor Cyan
}

function Find-Python310Plus {
    # 1) Windows Python launcher
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        try {
            $ver = & py -3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}|{sys.executable}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver) {
                $parts = $ver.Trim().Split('|', 2)
                $nums = $parts[0].Split('.')
                if ([int]$nums[0] -eq 3 -and [int]$nums[1] -ge 10 -and (Test-Path $parts[1])) {
                    return $parts[1]
                }
            }
        } catch {}
    }

    # 2) python on PATH (ignore Windows Store stub)
    $pyCmds = Get-Command python -All -ErrorAction SilentlyContinue
    foreach ($cmd in $pyCmds) {
        if ($cmd.Source -like "*WindowsApps*") { continue }
        try {
            $ver = & $cmd.Source -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver) {
                $nums = $ver.Trim().Split('.')
                if ([int]$nums[0] -eq 3 -and [int]$nums[1] -ge 10) {
                    return $cmd.Source
                }
            }
        } catch {}
    }

    # 3) Standard per-user / system install paths
    $candidates = @()
    $localPyRoot = Join-Path $env:LOCALAPPDATA "Programs\Python"
    if (Test-Path $localPyRoot) {
        $candidates += Get-ChildItem $localPyRoot -Directory -Filter "Python3*" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            ForEach-Object { Join-Path $_.FullName "python.exe" }
    }
    $pfRoot = Join-Path $env:ProgramFiles "Python3*"
    $candidates += Get-ChildItem $pfRoot -Directory -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending |
        ForEach-Object { Join-Path $_.FullName "python.exe" }

    foreach ($exe in $candidates) {
        if (-not (Test-Path $exe)) { continue }
        try {
            $ver = & $exe -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $ver) {
                $nums = $ver.Trim().Split('.')
                if ([int]$nums[0] -eq 3 -and [int]$nums[1] -ge 10) {
                    return $exe
                }
            }
        } catch {}
    }
    return $null
}

function Refresh-Path {
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$user;$machine"
}

Write-Host "=====================================================" -ForegroundColor Yellow
Write-Host "  Book OCR Studio - Windows 원클릭 자동 설치기" -ForegroundColor Yellow
Write-Host "  설치 위치: $InstallDir" -ForegroundColor Gray
Write-Host "=====================================================" -ForegroundColor Yellow

# Step 1: Detect or install Python 3.10+
Write-Step "1/5 Python 3.10 이상 확인 중..."
$PythonExe = Find-Python310Plus
if (-not $PythonExe) {
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Host "Python이 설치되어 있지 않습니다. winget으로 Python 3.13 자동 설치를 시도합니다..." -ForegroundColor Yellow
        & winget install -e --id Python.Python.3.13 --accept-package-agreements --accept-source-agreements
        Refresh-Path
        $PythonExe = Find-Python310Plus
    }
}
if (-not $PythonExe) {
    Write-Host ""
    Write-Host "[안내] Python 3.10 이상을 자동으로 찾지 못했습니다." -ForegroundColor Red
    Write-Host "열리는 공식 다운로드 페이지에서 Python을 설치할 때 'Add python.exe to PATH'에 체크한 뒤, 이 설치 파일을 다시 실행해 주세요." -ForegroundColor Yellow
    try { Start-Process "https://www.python.org/downloads/" } catch {}
    exit 1
}
Write-Host "Python 확인 완료: $PythonExe" -ForegroundColor Green

# Step 2: Download or update Book OCR Studio source
Write-Step "2/5 Book OCR Studio 최신 파일 받는 중..."
$hasGit = [bool](Get-Command git -ErrorAction SilentlyContinue)
$isGitRepo = Test-Path (Join-Path $InstallDir ".git")

if ($hasGit -and $isGitRepo) {
    Write-Host "기존 설치본 발견 - git pull로 업데이트합니다..."
    & git -C $InstallDir pull --ff-only
    if ($LASTEXITCODE -ne 0) {
        Write-Host "경고: git pull에 실패하여 기존 파일을 유지합니다." -ForegroundColor Yellow
    }
} elseif ($hasGit -and -not (Test-Path $InstallDir)) {
    & git clone --depth 1 $RepoUrl $InstallDir
    if ($LASTEXITCODE -ne 0) {
        throw "GitHub 저장소 복제에 실패했습니다."
    }
} else {
    $tmpRoot = Join-Path $env:TEMP ("bookocr_setup_" + [Guid]::NewGuid().ToString("N"))
    $tmpZip = Join-Path $tmpRoot "repo.zip"
    $tmpExtract = Join-Path $tmpRoot "extract"
    try {
        New-Item -ItemType Directory -Force -Path $tmpExtract | Out-Null
        New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
        Invoke-WebRequest -Uri $ZipUrl -OutFile $tmpZip -UseBasicParsing
        Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force
        $srcFolder = Get-ChildItem $tmpExtract -Directory | Select-Object -First 1
        if (-not $srcFolder) {
            throw "압축 해제된 소스 폴더를 찾지 못했습니다."
        }
        # Copy files over without deleting existing .venv or .env
        Get-ChildItem $srcFolder.FullName -Force | ForEach-Object {
            if ($_.Name -eq ".venv" -or $_.Name -eq ".env") { return }
            $dest = Join-Path $InstallDir $_.Name
            if ($_.PSIsContainer) {
                New-Item -ItemType Directory -Force -Path $dest | Out-Null
                Copy-Item -Path (Join-Path $_.FullName "*") -Destination $dest -Recurse -Force
            } else {
                Copy-Item -Path $_.FullName -Destination $dest -Force
            }
        }
        Write-Host "ZIP 다운로드 및 반영 완료." -ForegroundColor Green
    } finally {
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue $tmpRoot
    }
}

# Step 3: Create venv & install packages
Write-Step "3/5 가상환경(.venv) 및 OCR 패키지 설치 중... (최초 2~3분 소요)"
$VenvDir = Join-Path $InstallDir ".venv"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VenvPyw = Join-Path $VenvDir "Scripts\pythonw.exe"

if (-not (Test-Path $VenvPy)) {
    & $PythonExe -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "가상환경(.venv) 생성에 실패했습니다."
    }
}

& $VenvPy -m pip install --upgrade pip --disable-pip-version-check

$ReqFile = Join-Path $InstallDir "requirements.txt"
if (Test-Path $ReqFile) {
    & $VenvPy -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "OpenVINO 포함 설치에 실패했습니다. ONNX 호환 모드로 재시도합니다..." -ForegroundColor Yellow
        $FallbackReq = Join-Path $env:TEMP "bookocr_requirements_fallback.txt"
        Get-Content $ReqFile | Where-Object { $_ -notmatch '^\s*openvino\s*$' } | Set-Content -Path $FallbackReq -Encoding ASCII
        & $VenvPy -m pip install -r $FallbackReq
        $rc = $LASTEXITCODE
        Remove-Item -Force -ErrorAction SilentlyContinue $FallbackReq
        if ($rc -ne 0) {
            throw "필수 파이썬 패키지 설치에 실패했습니다."
        }
    }
} else {
    throw "requirements.txt 파일을 찾을 수 없습니다: $ReqFile"
}

# Step 4: Register Startup shortcut, bookocr:// protocol, and Desktop icon
Write-Step "4/5 바탕화면 아이콘, 자동 시작, bookocr:// 프로토콜 등록 중..."
$InstallerPy = Join-Path $InstallDir "install_autostart.py"
& $VenvPy -B $InstallerPy
if ($LASTEXITCODE -ne 0) {
    throw "바로가기/프로토콜 등록에 실패했습니다."
}

# Step 5: Launch Book OCR Studio
Write-Step "5/5 Book OCR Studio 실행 중..."
$LauncherPyw = Join-Path $InstallDir "launch_studio.pyw"
Start-Process -FilePath $VenvPyw -ArgumentList "`"$LauncherPyw`"" -WorkingDirectory $InstallDir

Write-Host ""
Write-Host "=====================================================" -ForegroundColor Green
Write-Host "  설치가 완료되었습니다!" -ForegroundColor Green
Write-Host "  - 바탕화면 [Book OCR Studio] 아이콘으로 언제든 열 수 있습니다." -ForegroundColor White
Write-Host "  - Fourons Hub (https://fourons-hub.pages.dev/)에서도 바로 열립니다." -ForegroundColor White
Write-Host "  - 변환 결과 폴더: $env:USERPROFILE\Downloads\AutoOCR_Output" -ForegroundColor Gray
Write-Host "=====================================================" -ForegroundColor Green
