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

$destinationPrefix = $destinationRoot.TrimEnd("\", "/") + [IO.Path]::DirectorySeparatorChar
$manifestPath = Join-Path $destinationRoot ".grpo-sync-manifest.json"

function Resolve-SafeDestinationPath {
    param([string]$RelativePath)

    if ([IO.Path]::IsPathRooted($RelativePath)) {
        throw "Refusing to use a rooted repository path: $RelativePath"
    }
    $targetPath = [IO.Path]::GetFullPath((Join-Path $destinationRoot $RelativePath))
    if (-not $targetPath.StartsWith($destinationPrefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to access outside the destination: $RelativePath"
    }
    return $targetPath
}

function Get-SHA256 {
    param([string]$Path)

    $stream = [IO.File]::OpenRead($Path)
    $algorithm = [Security.Cryptography.SHA256]::Create()
    try {
        return [BitConverter]::ToString($algorithm.ComputeHash($stream)).Replace("-", "")
    }
    finally {
        $algorithm.Dispose()
        $stream.Dispose()
    }
}

function Write-GitBlob {
    param(
        [string]$RelativePath,
        [string]$TargetPath
    )

    $targetDirectory = Split-Path -Parent $TargetPath
    if (-not (Test-Path -LiteralPath $targetDirectory -PathType Container)) {
        New-Item -ItemType Directory -Path $targetDirectory | Out-Null
    }

    $temporaryPath = "$TargetPath.sync-tmp"
    $startInfo = [Diagnostics.ProcessStartInfo]::new()
    $startInfo.FileName = "git"
    $startInfo.UseShellExecute = $false
    $startInfo.RedirectStandardOutput = $true
    $startInfo.RedirectStandardError = $true
    # Use Arguments instead of ProcessStartInfo.ArgumentList so the hook also
    # works in Windows PowerShell 5.1.
    $startInfo.Arguments = (
        "-C `"$repositoryRoot`" cat-file blob `"HEAD:$RelativePath`""
    )

    $process = [Diagnostics.Process]::new()
    $process.StartInfo = $startInfo
    try {
        if (-not $process.Start()) {
            throw "Unable to start git while reading $RelativePath"
        }
        $output = [IO.File]::Create($temporaryPath)
        try {
            $process.StandardOutput.BaseStream.CopyTo($output)
        }
        finally {
            $output.Dispose()
        }
        $errorText = $process.StandardError.ReadToEnd()
        $process.WaitForExit()
        if ($process.ExitCode -ne 0) {
            throw "Unable to read HEAD:$RelativePath`n$errorText"
        }
        Move-Item -LiteralPath $temporaryPath -Destination $TargetPath -Force
    }
    finally {
        $process.Dispose()
        if (Test-Path -LiteralPath $temporaryPath) {
            Remove-Item -LiteralPath $temporaryPath -Force
        }
    }
}

function Remove-EmptyParentDirectories {
    param([string]$StartDirectory)

    $directory = $StartDirectory
    while (
        $directory -ne $destinationRoot -and
        $directory.StartsWith($destinationPrefix, [StringComparison]::OrdinalIgnoreCase)
    ) {
        if (Get-ChildItem -Force -LiteralPath $directory | Select-Object -First 1) {
            break
        }
        Remove-Item -LiteralPath $directory
        $directory = Split-Path -Parent $directory
    }
}

$trackedFiles = @(
    & git -C $repositoryRoot -c core.quotepath=false ls-tree -r --name-only HEAD
)
if ($LASTEXITCODE -ne 0) {
    throw "Unable to list files from HEAD."
}

$previousFiles = @()
if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
    $previousManifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
    if ($previousManifest.version -ne 1) {
        throw "Unsupported sync manifest version in $manifestPath"
    }
    $previousFiles = @($previousManifest.files)
}

$currentPathSet = [Collections.Generic.HashSet[string]]::new(
    [StringComparer]::OrdinalIgnoreCase
)
foreach ($relativePath in $trackedFiles) {
    $null = $currentPathSet.Add($relativePath)
}

$removedCount = 0
$preservedCount = 0
foreach ($entry in $previousFiles) {
    $relativePath = [string]$entry.path
    if ($currentPathSet.Contains($relativePath)) {
        continue
    }
    $targetPath = Resolve-SafeDestinationPath $relativePath
    if (-not (Test-Path -LiteralPath $targetPath -PathType Leaf)) {
        continue
    }
    $currentHash = Get-SHA256 $targetPath
    if ($currentHash -ne [string]$entry.sha256) {
        Write-Warning "Preserved locally modified stale file: $relativePath"
        $preservedCount += 1
        continue
    }
    Remove-Item -LiteralPath $targetPath -Force
    Remove-EmptyParentDirectories (Split-Path -Parent $targetPath)
    $removedCount += 1
}

$manifestFiles = @()
$copiedCount = 0
foreach ($relativePath in $trackedFiles) {
    $targetPath = Resolve-SafeDestinationPath $relativePath
    Write-GitBlob -RelativePath $relativePath -TargetPath $targetPath
    $manifestFiles += [pscustomobject]@{
        path = $relativePath
        sha256 = Get-SHA256 $targetPath
    }
    $copiedCount += 1
}

$manifest = [pscustomobject]@{
    version = 1
    commit = (& git -C $repositoryRoot rev-parse HEAD).Trim()
    files = $manifestFiles
}
[IO.File]::WriteAllText(
    $manifestPath,
    ($manifest | ConvertTo-Json -Depth 4),
    [Text.UTF8Encoding]::new($false)
)

Write-Output (
    "Synced $copiedCount files from HEAD to $destinationRoot; " +
    "removed $removedCount stale files; preserved $preservedCount locally modified stale files."
)

