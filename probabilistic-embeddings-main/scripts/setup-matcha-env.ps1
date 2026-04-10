param(
    [string]$PythonExe = "",
    [string]$EnvPath = ".venv_matcha"
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path | Split-Path -Parent
$upstreamRoot = Join-Path $repoRoot "src\probabilistic_embeddings\third_party\matcha_tts_upstream"
$envRoot = Join-Path $repoRoot $EnvPath

$pythonCandidates = @()
if ($PythonExe) {
    $pythonCandidates += $PythonExe
}
$pythonCandidates += @("py -3.11", "python")

$selected = $null
foreach ($candidate in $pythonCandidates) {
    try {
        if ($candidate -like "* *") {
            Invoke-Expression "$candidate --version" | Out-Null
            $selected = $candidate
            break
        } else {
            & $candidate --version | Out-Null
            $selected = $candidate
            break
        }
    } catch {
    }
}

if (-not $selected) {
    throw "Could not find a Python interpreter. Pass -PythonExe explicitly."
}

if ($selected -like "* *") {
    Invoke-Expression "$selected -m venv `"$envRoot`""
} else {
    & $selected -m venv $envRoot
}

$envPython = Join-Path $envRoot "Scripts\python.exe"
& $envPython -m pip install --upgrade pip setuptools wheel
& $envPython -m pip install -e $upstreamRoot

Write-Host "Matcha environment created at $envRoot"
$usage = '.\run.ps1 matcha-infer --matcha-python "{0}" --matcha-text "Hello world"' -f $envPython
Write-Host "Use with: $usage"
