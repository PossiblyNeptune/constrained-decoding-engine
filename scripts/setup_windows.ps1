# Setup for the constrained decoding project on Windows.
# Run from a "Developer PowerShell for VS" so the MSVC compiler is on PATH.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Check($what) { if ($LASTEXITCODE -ne 0) { throw "$what failed (exit code $LASTEXITCODE). See output above." } }
function Test-Cmd($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }

Write-Host "== Checking tools =="
if (-not (Test-Cmd python)) { throw "Python not found. Install Python 3.9+ and re-run." }
python --version
if (-not (Test-Cmd git)) { Write-Warning "git not found (optional, but recommended)." }

$hasCompiler = (Test-Cmd cl) -or (Test-Cmd g++) -or (Test-Cmd clang++)
if (-not $hasCompiler) {
    throw "No C++ compiler on PATH. Install Visual Studio Build Tools ('Desktop development with C++') and re-run from a Developer PowerShell for VS, or install MinGW-w64."
}

Write-Host "== Creating virtual environment =="
if (-not (Test-Path .venv)) { python -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install -U pip
Check "pip upgrade"

Write-Host "== Installing build and test dependencies =="
& .\.venv\Scripts\python.exe -m pip install cmake ninja pybind11 scikit-build-core numpy pytest regex jsonschema
Check "dependency install"

Write-Host "== Building the C++ extension =="
& .\.venv\Scripts\python.exe -m pip install .
Check "C++ extension build"

Write-Host "== Running tests =="
& .\.venv\Scripts\python.exe -m pytest -q
Check "tests"

Write-Host "== Toy demo =="
& .\.venv\Scripts\python.exe examples\toy_demo.py
Check "toy demo"

Write-Host ""
Write-Host "Setup complete. Activate with:  .venv\Scripts\activate"
