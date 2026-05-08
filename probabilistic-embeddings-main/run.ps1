param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet("tests", "train", "test", "cval", "evaluate", "evaluate-cval", "hopt", "hopt-cval", "trace-embedder", "hifigan-infer", "hifigan-benchmark", "matcha-infer", "matcha-benchmark", "bigvgan-infer", "bigvgan-benchmark", "vits-infer", "vits-benchmark", "preprocess-asvspoof", "robustness-asvspoof")]
    [string]$Command,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Args
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$candidates = @(
    (Join-Path $repoRoot ".venv311\Scripts\python.exe"),
    (Join-Path $repoRoot ".venv38\Scripts\python.exe"),
    (Join-Path $repoRoot ".venv\Scripts\python.exe")
)
$python = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $python) {
    throw "Python environment not found. Expected one of: $($candidates -join ', ')"
}

Push-Location $repoRoot
try {
    $env:PYTHONPATH = if ([string]::IsNullOrEmpty($env:PYTHONPATH)) {
        "src"
    } else {
        "src;$env:PYTHONPATH"
    }
    # Old tensorboardX/Catalyst builds rely on the pure-Python protobuf runtime on newer Python versions.
    $env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION = "python"
    if ($Command -eq "tests") {
        & $python -m pytest @Args
    } else {
        & $python -m probabilistic_embeddings $Command @Args
    }
}
finally {
    Pop-Location
}
