# Installs (or updates) the Film Stabilizer OFX plugin for VEGAS Pro.
# Copies build\bundle\FilmStabilizer.ofx.bundle to the standard OFX folder,
# which needs administrator rights: the script asks for elevation itself.
#
#   pwsh -File tools\install.ps1            install / update
#   pwsh -File tools\install.ps1 -Uninstall remove
param([switch]$Uninstall)

$ErrorActionPreference = 'Stop'
$src = Join-Path $PSScriptRoot '..\build\bundle\FilmStabilizer.ofx.bundle'
$dstRoot = Join-Path $env:CommonProgramFiles 'OFX\Plugins'
$dst = Join-Path $dstRoot 'FilmStabilizer.ofx.bundle'

$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $isAdmin) {
    $argList = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"")
    if ($Uninstall) { $argList += '-Uninstall' }
    $exe = (Get-Process -Id $PID).Path
    $p = Start-Process -FilePath $exe -ArgumentList $argList -Verb RunAs -Wait -PassThru
    exit $p.ExitCode
}

if (Get-Process -Name 'vegas*' -ErrorAction SilentlyContinue) {
    Write-Warning 'VEGAS Pro is running. Close it first so the plugin file is not in use.'
    Start-Sleep -Seconds 3
    exit 1
}

if ($Uninstall) {
    if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
    Write-Host "Removed $dst"
    exit 0
}

if (-not (Test-Path (Join-Path $src 'Contents\Win64\FilmStabilizer.ofx'))) {
    Write-Error "Build the plugin first: $src not found"
}
New-Item -ItemType Directory -Force $dstRoot | Out-Null
if (Test-Path $dst) { Remove-Item -Recurse -Force $dst }
Copy-Item -Recurse $src $dst
Write-Host "Installed to $dst"
Start-Sleep -Seconds 2
exit 0
