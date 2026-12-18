# Builds the plugin (Release) and packages it into dist\FilmStabilizerSetup-<version>.exe.
# Needs: Visual Studio 2022 (C++), CMake, the dependencies in external\ (see README.md)
# and Inno Setup 6:
#   winget install JRSoftware.InnoSetup
# The version comes from kVersionMajor/kVersionMinor in src\ofx\film_stabilizer_ofx.cpp.
# The plugin uses the DLL C++ runtime, so the setup bundles vc_redist.x64.exe from
# the Visual Studio that compiled it and installs it on PCs that have an older one.

param(
    [switch]$SkipBuild,   # package the existing build\ output without rebuilding
    [string]$VcRedist     # vc_redist.x64.exe to bundle (default: from the compiler's VS install)
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$build = Join-Path $root 'build'
$cache = Join-Path $build 'CMakeCache.txt'

function Find-Iscc {
    $cmd = Get-Command ISCC.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $keys = 'HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1',
            'HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1',
            'HKCU:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1'
    foreach ($k in $keys) {
        $loc = (Get-ItemProperty $k -ErrorAction SilentlyContinue).InstallLocation
        if ($loc -and (Test-Path (Join-Path $loc 'ISCC.exe'))) { return Join-Path $loc 'ISCC.exe' }
    }
    throw 'Inno Setup 6 not found. Install it with: winget install JRSoftware.InnoSetup'
}

function Get-CacheValue([string]$name) {
    $m = Select-String -Path $cache -Pattern "^$name(:[A-Z]+)?=(.*)$" | Select-Object -First 1
    if ($m) { return $m.Matches[0].Groups[2].Value }
}

# --- Version
$src = Get-Content (Join-Path $root 'src\ofx\film_stabilizer_ofx.cpp') -Raw
$m = [regex]::Match($src, 'kVersionMajor\s*=\s*(\d+)\s*,\s*kVersionMinor\s*=\s*(\d+)')
if (-not $m.Success) { throw 'Could not read kVersionMajor/kVersionMinor from src\ofx\film_stabilizer_ofx.cpp' }
$version = "$($m.Groups[1].Value).$($m.Groups[2].Value)"

# --- Build
if (-not $SkipBuild) {
    if (-not (Test-Path (Join-Path $root 'external\opencv-install')) -or
        -not (Test-Path (Join-Path $root 'external\openfx\include'))) {
        throw 'Dependencies missing in external\. Fetch and build them as described in README.md (Building).'
    }
    # A build folder configured for another checkout location can't be reused.
    if (Test-Path $cache) {
        $home_ = Get-CacheValue 'CMAKE_HOME_DIRECTORY'
        if ($home_ -and ((Resolve-Path $home_ -ErrorAction SilentlyContinue).Path -ne (Resolve-Path $root).Path)) {
            Write-Host "build\ was configured for $home_; recreating it."
            Remove-Item -Recurse -Force $build
        }
    }
    if (-not (Test-Path $cache)) {
        cmake -S $root -B $build -G 'Visual Studio 17 2022' -A x64
        if ($LASTEXITCODE) { throw 'CMake configure failed' }
    }
    cmake --build $build --config Release
    if ($LASTEXITCODE) { throw 'Build failed' }
}

$ofx = Join-Path $build 'bundle\FilmStabilizer.ofx.bundle\Contents\Win64\FilmStabilizer.ofx'
if (-not (Test-Path $ofx)) { throw "Missing $ofx. Build the plugin first." }

# --- VC++ runtime to bundle: the newest redist of the Visual Studio that compiled the plugin
# (VS generators don't cache the compiler path; the linker sits in the same toolset folder.)
$linker = Get-CacheValue 'CMAKE_LINKER'
$toolset = [regex]::Match("$linker", '[\\/]MSVC[\\/](\d+\.\d+)\.').Groups[1].Value
if (-not $VcRedist) {
    $vsRoot = [regex]::Match("$linker", '^(.*?)[\\/]VC[\\/]Tools[\\/]').Groups[1].Value
    if (-not $vsRoot) { throw "Could not find the Visual Studio folder from the linker path '$linker'. Pass -VcRedist." }
    $VcRedist = Get-ChildItem (Join-Path $vsRoot 'VC\Redist\MSVC') -Recurse -Filter 'vc_redist.x64.exe' -ErrorAction SilentlyContinue |
        Sort-Object { [version]$_.VersionInfo.ProductVersion } | Select-Object -Last 1 -ExpandProperty FullName
    if (-not $VcRedist) { throw "No vc_redist.x64.exe under $vsRoot\VC\Redist\MSVC. Pass -VcRedist." }
}
$vcVer = [version](Get-Item $VcRedist).VersionInfo.ProductVersion
Write-Host "Bundling VC++ runtime $vcVer ($VcRedist)"
if ($toolset -and ([version]"$($vcVer.Major).$($vcVer.Minor)" -lt [version]$toolset)) {
    Write-Warning "The redistributable ($vcVer) is older than the compiler toolset ($toolset). The plugin may fail to load on PCs with that runtime."
}

# --- Package
$iscc = Find-Iscc
& $iscc /Qp "/DAppVersion=$version" "/DVcRedist=$VcRedist" `
    "/DVcMajor=$($vcVer.Major)" "/DVcMinor=$($vcVer.Minor)" "/DVcBld=$($vcVer.Build)" `
    (Join-Path $root 'installer\FilmStabilizer.iss')
if ($LASTEXITCODE) { throw 'Inno Setup compile failed' }

$out = Join-Path $root "dist\FilmStabilizerSetup-$version.exe"
Write-Host "`nInstaller: $out"
