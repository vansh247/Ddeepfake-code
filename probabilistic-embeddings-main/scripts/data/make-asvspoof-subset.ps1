param(
    [Parameter(Mandatory = $true)]
    [string]$SourceRoot,

    [Parameter(Mandatory = $true)]
    [string]$ProtocolPath,

    [Parameter(Mandatory = $true)]
    [string]$DestinationRoot,

    [int]$Count = 500,

    [int]$Seed = 0
)

$ErrorActionPreference = "Stop"

$sourceFlac = Join-Path $SourceRoot "flac"
if (-not (Test-Path $sourceFlac)) {
    throw "Missing flac directory: $sourceFlac"
}

if (-not (Test-Path $ProtocolPath)) {
    throw "Missing protocol file: $ProtocolPath"
}

$destFlac = Join-Path $DestinationRoot "flac"
New-Item -ItemType Directory -Force -Path $destFlac | Out-Null

$allLines = Get-Content $ProtocolPath | Where-Object { $_.Trim() -ne "" }
if (-not $allLines) {
    throw "Protocol file is empty: $ProtocolPath"
}

$labeled = @{}
foreach ($line in $allLines) {
    if ($line -match '\b(bonafide|spoof)\b') {
        $label = $matches[1].ToLowerInvariant()
        if (-not $labeled.ContainsKey($label)) {
            $labeled[$label] = New-Object System.Collections.Generic.List[string]
        }
        $labeled[$label].Add($line)
    }
}

$random = [System.Random]::new($Seed)
if ($labeled.Count -ge 2) {
    $lines = New-Object System.Collections.Generic.List[string]
    $labels = $labeled.Keys | Sort-Object
    $basePerLabel = [Math]::Floor($Count / $labels.Count)
    $remainder = $Count % $labels.Count

    foreach ($label in $labels) {
        $take = $basePerLabel
        if ($remainder -gt 0) {
            $take += 1
            $remainder -= 1
        }
        $pool = $labeled[$label] | Sort-Object { $random.Next() }
        foreach ($selectedLine in ($pool | Select-Object -First ([Math]::Min($take, $pool.Count)))) {
            $lines.Add([string]$selectedLine)
        }
    }

    if ($lines.Count -lt $Count) {
        $selected = [System.Collections.Generic.HashSet[string]]::new($lines)
        $remaining = $allLines | Where-Object { -not $selected.Contains($_) } | Sort-Object { $random.Next() }
        foreach ($selectedLine in ($remaining | Select-Object -First ($Count - $lines.Count))) {
            $lines.Add([string]$selectedLine)
        }
    }

    $lines = $lines | Sort-Object { $random.Next() }
} else {
    $lines = $allLines | Sort-Object { $random.Next() } | Select-Object -First $Count
}

if (-not $lines) {
    throw "Protocol file is empty: $ProtocolPath"
}

$protocolName = Split-Path $ProtocolPath -Leaf
$destProtocol = Join-Path $DestinationRoot $protocolName
$lines | Set-Content $destProtocol

foreach ($line in $lines) {
    $tokens = $line -split '\s+'
    $utteranceId = $null
    foreach ($token in $tokens) {
        $candidate = Join-Path $sourceFlac ($token + ".flac")
        if (Test-Path $candidate) {
            $utteranceId = $token
            break
        }
    }

    if (-not $utteranceId) {
        throw "Could not match protocol line to a FLAC file: $line"
    }

    Copy-Item (Join-Path $sourceFlac ($utteranceId + ".flac")) $destFlac -Force
}

Write-Host "Created subset at $DestinationRoot with $($lines.Count) samples."
