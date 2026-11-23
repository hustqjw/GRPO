[CmdletBinding()]
param(
    [string]$Destination
)

$ErrorActionPreference = "Stop"

$repositoryRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path

if ([string]::IsNullOrWhiteSpace($Destination)) {
    $Destination = (& git -C $repositoryRoot config --local --get sync.destination)
    if ($LASTEXITCODE -ne 0) {
        $Destination = $null
    }
}

if ([string]::IsNullOrWhiteSpace($Destination)) {
    throw "No destination was supplied. Set one with: git config --local sync.destination <path>"
}

if (-not (Test-Path -LiteralPath $Destination -PathType Container)) {
    New-Item -ItemType Directory -Path $Destination | Out-Null
}

$destinationRoot = (Resolve-Path -LiteralPath $Destination).Path
if ($destinationRoot -eq $repositoryRoot) {
    throw "The synchronization destination cannot be the Git working tree itself."
}

$trackedFiles = @(& git -C $repositoryRoot ls-files)
if ($LASTEXITCODE -ne 0) {
    throw "Unable to list Git-tracked files."
}

$destinationPrefix = $destinationRoot.TrimEnd("\", "/") + [IO.Path]::DirectorySeparatorChar
$copiedCount = 0

foreach ($relativePath in $trackedFiles) {
    $sourcePath = Join-Path $repositoryRoot $relativePath
    if (-not (Test-Path -LiteralPath $sourcePath -PathType Leaf)) {
        continue
    }

    $targetPath = [IO.Path]::GetFullPath((Join-Path $destinationRoot $relativePath))
    if (-not $targetPath.StartsWith($destinationPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to copy outside the destination: $relativePath"
    }

    $targetDirectory = Split-Path -Parent $targetPath
    if (-not (Test-Path -LiteralPath $targetDirectory -PathType Container)) {
        New-Item -ItemType Directory -Path $targetDirectory | Out-Null
    }

    Copy-Item -LiteralPath $sourcePath -Destination $targetPath -Force
    $copiedCount += 1
}

Write-Output "Synced $copiedCount Git-tracked files to $destinationRoot"

