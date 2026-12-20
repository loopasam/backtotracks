# Forward the Python CLI unchanged. REPRO_PYTHON can point to a virtual environment.
$ErrorActionPreference = 'Stop'
$pythonFile = $env:REPRO_PYTHON
if (-not $pythonFile) {
    $pythonFile = (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
}
& $pythonFile -X utf8 -B -u (Join-Path $PSScriptRoot 'reproduce.py') @args
if ($LASTEXITCODE -ne 0) { throw "Back to Tracks exited with code $LASTEXITCODE" }
