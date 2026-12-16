<#
.SYNOPSIS
    Copies all installable Sauce mods to your SauceMods directory.

.DESCRIPTION
    Copies mod folders containing manifest.json, including their nested files.
    Existing matching files are overwritten; destination-only files are preserved.
    Run with -WhatIf to preview without creating or changing files.

.PARAMETER Destination
    Defaults to OneDrive\Documents\SauceMods under the current user's profile.

.EXAMPLE
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\copy_sauce_mods.ps1

.EXAMPLE
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\tools\copy_sauce_mods.ps1 -WhatIf
#>

[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [ValidateNotNullOrEmpty()]
    [string]$Destination = (Join-Path $env:USERPROFILE 'OneDrive\Documents\SauceMods')
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$modsPath = (Resolve-Path -LiteralPath (Join-Path (Split-Path -Parent $PSScriptRoot) 'mods')).ProviderPath
$destinationPath = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Destination)
if ($destinationPath.TrimEnd('\').Equals($modsPath.TrimEnd('\'), [StringComparison]::OrdinalIgnoreCase) -or
    $destinationPath.StartsWith($modsPath.TrimEnd('\') + '\', [StringComparison]::OrdinalIgnoreCase)) {
    throw 'Destination must not be the source mods directory or a directory inside it.'
}
if ((Test-Path -LiteralPath $destinationPath) -and
    -not (Test-Path -LiteralPath $destinationPath -PathType Container)) {
    throw "Destination is not a directory: $destinationPath"
}

$mods = @(Get-ChildItem -LiteralPath $modsPath -Directory | Where-Object {
    Test-Path -LiteralPath (Join-Path $_.FullName 'manifest.json') -PathType Leaf
} | Sort-Object Name)
if ($mods.Count -eq 0) {
    throw "No installable mods found in $modsPath"
}

foreach ($mod in $mods) {
    $target = Join-Path $destinationPath $mod.Name
    if ($PSCmdlet.ShouldProcess($target, 'Copy mod, overwriting matching files and preserving other files')) {
        New-Item -ItemType Directory -Path $destinationPath -Force | Out-Null
        Copy-Item -LiteralPath $mod.FullName -Destination $destinationPath -Recurse -Force
        Write-Host "Copied $($mod.Name) to $target"
    }
}
