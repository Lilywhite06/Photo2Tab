[CmdletBinding()]
param(
    [string]$Python
)

$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $Python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
}
$pythonExe = (Get-Item -LiteralPath $Python -ErrorAction Stop).FullName
$previousCache = $env:PYINSTALLER_CONFIG_DIR
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYINSTALLER_CONFIG_DIR = Join-Path $PSScriptRoot '.build\cache'
    $pythonLicense = & $pythonExe -B -c "import sys; from pathlib import Path; print(Path(sys.base_prefix) / 'LICENSE.txt')"
    if ($LASTEXITCODE -ne 0) {
        throw 'Could not locate the base Python distribution.'
    }
    $dataArguments = @()
    if (Test-Path -LiteralPath $pythonLicense -PathType Leaf) {
        $dataArguments += @('--add-data', "${pythonLicense}:licenses/python")
    }
    & $pythonExe -B -m PyInstaller --noconfirm --onedir --windowed --name Photo2Tab `
        --additional-hooks-dir packaging --copy-metadata Pillow --copy-metadata PyInstaller `
        --distpath .build\bundle --workpath .build\work --specpath .build @dataArguments app.py
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed (exit code $LASTEXITCODE)."
    }
    Copy-Item -LiteralPath THIRD_PARTY_NOTICES.md -Destination '.build\bundle\Photo2Tab'

    New-Item -ItemType Directory -Path dist -Force | Out-Null
    $archive = Join-Path $PSScriptRoot 'dist\Photo2Tab-win-x64.zip'
    Compress-Archive -LiteralPath '.build\bundle\Photo2Tab' -DestinationPath $archive -Force
    Get-Item -LiteralPath $archive
} finally {
    $env:PYINSTALLER_CONFIG_DIR = $previousCache
    Pop-Location
}
