param(
    [switch]$BuildOnly,
    [switch]$SkipBuild,
    [int]$Port = 8766
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$WebUiSrc = Join-Path $ProjectRoot "web-ui"
$DistDst = Join-Path $WebUiSrc "dist"
$BuildDir = Join-Path $env:LOCALAPPDATA "AI_Magic\web-ui-build"

Write-Host "=== AI Magic Studio Web UI Launcher ===" -ForegroundColor Cyan

if (-not $SkipBuild) {
    if (-not (Test-Path $WebUiSrc)) {
        Write-Error "Khong tim thay thu muc web-ui tai $WebUiSrc"
        exit 1
    }

    New-Item -ItemType Directory -Path $BuildDir -Force | Out-Null

    Write-Host "[1/3] Dong bo ma nguon web-ui sang NTFS cuc bo ($BuildDir)..." -ForegroundColor Yellow
    robocopy $WebUiSrc $BuildDir /MIR /XD node_modules dist .vite /XF *.local .npm_pkg_stamp package-lock.json /NFL /NDL /NJH /NJS /NC /NS | Out-Null
    if ($LASTEXITCODE -ge 8) {
        Write-Error "Loi robocopy khi dong bo web-ui (exit code $LASTEXITCODE)"
        exit 1
    }

    Push-Location $BuildDir
    try {
        $PkgJson = Join-Path $BuildDir "package.json"
        $PkgLock = Join-Path $BuildDir "package-lock.json"
        $NodeMods = Join-Path $BuildDir "node_modules"
        $StampFile = Join-Path $BuildDir ".npm_pkg_stamp"
        $CurrentStamp = (Get-FileHash $PkgJson -Algorithm SHA256).Hash
        if (Test-Path $PkgLock) {
            $CurrentStamp = $CurrentStamp + "_" + (Get-FileHash $PkgLock -Algorithm SHA256).Hash
        }
        $NeedInstall = $true
        if ((Test-Path $NodeMods) -and (Test-Path $StampFile)) {
            $SavedStamp = Get-Content $StampFile -Raw
            if ($SavedStamp.Trim() -eq $CurrentStamp) {
                $NeedInstall = $false
            }
        }

        if ($NeedInstall) {
            Write-Host "[2/3] Cai dat npm dependencies tren NTFS cuc bo..." -ForegroundColor Yellow
            & npm.cmd install
            if ($LASTEXITCODE -ne 0) {
                Write-Error "npm install that bai (exit code $LASTEXITCODE)"
                exit 1
            }
            Set-Content -Path $StampFile -Value $CurrentStamp -NoNewline
        } else {
            Write-Host "[2/3] node_modules da khop package.json, bo qua npm install." -ForegroundColor Green
        }

        Write-Host "[3/3] Build Vite + TypeScript (tsc -b && vite build)..." -ForegroundColor Yellow
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) {
            Write-Error "npm run build that bai (exit code $LASTEXITCODE)"
            exit 1
        }
    }
    finally {
        Pop-Location
    }

    $BuiltDist = Join-Path $BuildDir "dist"
    if (-not (Test-Path $BuiltDist)) {
        Write-Error "Khong tim thay thu muc dist sau khi build: $BuiltDist"
        exit 1
    }

    if (Test-Path $DistDst) {
        Remove-Item -Path $DistDst -Recurse -Force
    }
    New-Item -ItemType Directory -Path $DistDst -Force | Out-Null
    robocopy $BuiltDist $DistDst /E /NFL /NDL /NJH /NJS /NC /NS | Out-Null
    if ($LASTEXITCODE -ge 8) {
        Write-Error "Loi khi copy dist ve $DistDst (exit code $LASTEXITCODE)"
        exit 1
    }
    Write-Host "[OK] Da build va dong bo web-ui/dist thanh cong." -ForegroundColor Green
}

if ($BuildOnly) {
    exit 0
}

$PythonExe = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "[START] Khoi dong FastAPI Studio tai http://127.0.0.1:$Port ..." -ForegroundColor Cyan
Start-Process "http://127.0.0.1:$Port"
& $PythonExe -m uvicorn api_server:app --host 127.0.0.1 --port $Port
