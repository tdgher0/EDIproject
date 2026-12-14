# Start the app and keep downloaded model files inside the virtual environment.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root 'venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'Run scripts/setup_venv.ps1 before starting the estimator.'
}
$oldTorchHome = $env:TORCH_HOME
$env:TORCH_HOME = Join-Path $root 'venv/model-cache'
Push-Location -LiteralPath $root
try {
    & $python -m streamlit run src/app/app_final.py --server.address 127.0.0.1
    if ($LASTEXITCODE) { throw 'Streamlit stopped with an error.' }
}
finally {
    Pop-Location
    $env:TORCH_HOME = $oldTorchHome
}
