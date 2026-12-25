<#
Finds what RuinedFooocus needs on this Windows PC and offers to install what is missing.

  install_prerequisites.bat            Python, Node.js and Git (running RF from source)
  install_prerequisites.bat desktop    also Rust and the Visual Studio C++ Build Tools
                                       (building the desktop app with build_desktop.bat)
  install_prerequisites.bat check      only report; install nothing (exit 1 when something is missing)

Every item comes from its publisher through winget (Windows Package Manager) and is
installed only after you answer "y" for it. Without winget the official download
pages are listed instead.
#>
param(
    [ValidateSet("run", "desktop")] [string] $Target = "run",
    [switch] $Check
)

$ErrorActionPreference = "Stop"

function Update-SessionPath {
    # Installers add to the registry PATH; pick it up without reopening the window.
    $machine = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $user = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$machine;$user;$env:USERPROFILE\.cargo\bin"
}

function Invoke-Quiet([string] $Program, [string[]] $Arguments) {
    # Under "Stop", Windows PowerShell ends the script when a program writes to stderr,
    # as Windows' own "python" does on a PC without Python (it names the Microsoft Store).
    $ErrorActionPreference = "Continue"
    & $Program @Arguments 2>$null
}

function Test-Python {
    # The versions RuinedFooocus.bat accepts: PyTorch's and ONNX Runtime's packages set them.
    $candidates = @(, @("python"))
    foreach ($minor in 13, 12, 14, 11, 10) { $candidates += , @("py", "-3.$minor") }
    foreach ($candidate in $candidates) {
        $exe = Get-Command $candidate[0] -ErrorAction SilentlyContinue
        if (-not $exe) { continue }
        $arguments = @($candidate | Select-Object -Skip 1) + @("-c", "import sys; print('%d.%d' % sys.version_info[:2]); sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))")
        $version = Invoke-Quiet $exe.Source $arguments
        if ($LASTEXITCODE -eq 0 -and $version) { return "Python $version" }
    }
    return $null
}

function Test-Node {
    $node = Get-Command node -ErrorAction SilentlyContinue
    if (-not $node) { return $null }
    $version = (Invoke-Quiet $node.Source @("--version")) -replace "^v", ""
    if ($version -and [int]($version.Split(".")[0]) -ge 22) { return "Node.js $version" }
    return $null
}

function Test-Git {
    $git = Get-Command git -ErrorAction SilentlyContinue
    if ($git) { return (Invoke-Quiet $git.Source @("--version")) }
    return $null
}

function Test-Rust {
    $cargo = Get-Command cargo -ErrorAction SilentlyContinue
    if (-not $cargo -and (Test-Path "$env:USERPROFILE\.cargo\bin\cargo.exe")) {
        $cargo = Get-Item "$env:USERPROFILE\.cargo\bin\cargo.exe"
    }
    if (-not $cargo) { return $null }
    $path = if ($cargo.Source) { $cargo.Source } else { $cargo.FullName }
    return (Invoke-Quiet $path @("--version"))
}

function Test-BuildTools {
    $base = ${env:ProgramFiles(x86)}
    if (-not $base) { $base = "C:\Program Files (x86)" }
    $vswhere = Join-Path $base "Microsoft Visual Studio\Installer\vswhere.exe"
    if (-not (Test-Path $vswhere)) { return $null }
    $name = Invoke-Quiet $vswhere @("-products", "*", "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "displayName")
    if ($name) { return ($name | Select-Object -First 1) }
    return $null
}

$items = @(
    [pscustomobject]@{
        Name = "Python 3.12"; Why = "runs RuinedFooocus"; Test = ${function:Test-Python}
        WingetId = "Python.Python.3.12"; Override = $null; Url = "https://www.python.org/downloads/windows/"
        Profiles = @("run", "desktop")
    },
    [pscustomobject]@{
        Name = "Node.js LTS"; Why = "builds the browser interface"; Test = ${function:Test-Node}
        WingetId = "OpenJS.NodeJS.LTS"; Override = $null; Url = "https://nodejs.org"
        Profiles = @("run", "desktop")
    },
    [pscustomobject]@{
        Name = "Git"; Why = "application updates (and needed to build the desktop app)"; Test = ${function:Test-Git}
        WingetId = "Git.Git"; Override = $null; Url = "https://git-scm.com/download/win"
        Profiles = @("run", "desktop")
    },
    [pscustomobject]@{
        Name = "Rust (rustup, stable MSVC)"; Why = "builds the desktop app"; Test = ${function:Test-Rust}
        WingetId = "Rustlang.Rustup"; Override = $null; Url = "https://rustup.rs"
        Profiles = @("desktop")
    },
    [pscustomobject]@{
        Name = "Visual Studio C++ Build Tools"; Why = "Rust's MSVC linker and the Windows SDK for the desktop app"
        Test = ${function:Test-BuildTools}; WingetId = "Microsoft.VisualStudio.2022.BuildTools"
        Override = "--wait --passive --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
        Url = "https://visualstudio.microsoft.com/visual-cpp-build-tools/"
        Profiles = @("desktop")
    }
) | Where-Object { $_.Profiles -contains $Target }

Update-SessionPath
Write-Host "RuinedFooocus prerequisites ($(if ($Target -eq 'desktop') { 'running and building the desktop app' } else { 'running from source' })):"
$missing = @()
foreach ($item in $items) {
    $found = & $item.Test
    if ($found) {
        Write-Host ("  [ok]      {0}: {1}" -f $item.Name, $found)
    } else {
        Write-Host ("  [missing] {0} - {1}" -f $item.Name, $item.Why)
        $missing += $item
    }
}
if (-not $missing) {
    Write-Host "Everything needed is installed."
    exit 0
}
if ($Check) { exit 1 }

$winget = Get-Command winget -ErrorAction SilentlyContinue
if (-not $winget) {
    Write-Host ""
    Write-Host "winget (Windows Package Manager) is not available. Install these from their official pages:"
    foreach ($item in $missing) { Write-Host ("  {0}: {1}" -f $item.Name, $item.Url) }
    exit 1
}

Write-Host ""
Write-Host "Each item is downloaded from its publisher with winget. Large installs (the Build Tools"
Write-Host "are several GB) may ask for administrator permission."
$failed = @()
foreach ($item in $missing) {
    $answer = Read-Host ("Install {0} ({1})? [y/N]" -f $item.Name, $item.WingetId)
    if ($answer -notmatch "^(y|yes)$") {
        Write-Host ("  Skipped. Official page: {0}" -f $item.Url)
        $failed += $item
        continue
    }
    $arguments = @("install", "--id", $item.WingetId, "--exact", "--source", "winget",
        "--accept-package-agreements", "--accept-source-agreements")
    if ($item.Override) { $arguments += @("--override", $item.Override) }
    & $winget.Source @arguments
    Update-SessionPath
    if (& $item.Test) {
        Write-Host ("  Installed {0}." -f $item.Name)
    } else {
        Write-Host ("  {0} is still not found. If it just installed, open a new terminal; otherwise see {1}" -f $item.Name, $item.Url)
        $failed += $item
    }
}
Write-Host ""
if ($failed) {
    Write-Host "Still missing: $(($failed | ForEach-Object Name) -join ', ')."
    exit 1
}
Write-Host "Done. Open a new terminal so the new programs are on PATH, then start RuinedFooocus.bat$(if ($Target -eq 'desktop') { ' or build_desktop.bat' })."
exit 0
