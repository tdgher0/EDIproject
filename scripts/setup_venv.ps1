# Create or repair the Windows environment using a project-local CPython runtime.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$version = '3.14.6'
$runtime = Join-Path $root ".python-runtime/$version"
$base = Join-Path $runtime 'tools/python.exe'
$venv = Join-Path $root 'venv'
$python = Join-Path $venv 'Scripts/python.exe'

if (-not (Test-Path -LiteralPath $base)) {
    $download = Join-Path $root ".python-runtime/python-$version.zip"
    New-Item -ItemType Directory -Force (Split-Path -Parent $download) | Out-Null
    Invoke-WebRequest "https://www.nuget.org/api/v2/package/python/$version" -OutFile $download
    Expand-Archive -LiteralPath $download -DestinationPath $runtime -Force
}

# Upgrading a matching 3.14 environment preserves its installed packages.
$installed = Join-Path $venv 'pyvenv.cfg'
if ((Test-Path -LiteralPath $installed) -and
    ((Get-Content -LiteralPath $installed -Raw) -notmatch '(?m)^version\s*=\s*3\.14\.')) {
    throw 'Rename the existing venv before creating a Python 3.14 environment.'
}
& $base -m venv --upgrade $venv
if ($LASTEXITCODE) { throw 'Virtual environment creation failed.' }
& $python -m pip install -r (Join-Path $root 'requirements-dev.txt')
if ($LASTEXITCODE) { throw 'Dependency installation failed.' }
& $python -m pip check
if ($LASTEXITCODE) { throw 'The virtual environment has dependency conflicts.' }
