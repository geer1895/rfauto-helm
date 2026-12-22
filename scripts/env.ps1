# rfauto-helm portable local workspace environment (Windows PowerShell 5.1)
# Activates .venv, .toolchain (Rustup + Cargo), and MSVC Build Tools (when available) without touching global PATH.

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$VenvScripts = Join-Path $RepoRoot ".venv\Scripts"
$ToolchainDir = Join-Path $RepoRoot ".toolchain"

$env:RUSTUP_HOME = Join-Path $ToolchainDir "rustup"
$env:CARGO_HOME = Join-Path $ToolchainDir "cargo"
$env:CARGO_HTTP_MULTIPLEXING = "false"
$env:PYO3_PYTHON = Join-Path $VenvScripts "python.exe"
$env:PYTHONPATH = Join-Path $RepoRoot "python"
$env:UV_LINK_MODE = "copy"

# Import MSVC environment from VS2022_VCVARS override or vswhere.exe auto-detection if available.
$VcVars = $env:VS2022_VCVARS
if (-not $VcVars -or -not (Test-Path $VcVars)) {
    $VsWhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $VsWhere) {
        $VsInstall = & $VsWhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
        if ($VsInstall) {
            $Candidate = Join-Path $VsInstall "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $Candidate) {
                $VcVars = $Candidate
            }
        }
    }
}
if ($VcVars -and (Test-Path $VcVars)) {
    $envLines = cmd /c "`"$VcVars`" >nul 2>&1 && set"
    foreach ($line in $envLines) {
        if ($line -match "^([^=]+)=(.*)$") {
            $name = $matches[1]
            $val = $matches[2]
            if ($name -in @("INCLUDE", "LIB", "LIBPATH", "PATH", "WindowsSdkDir", "WindowsSDKVersion", "VCToolsInstallDir", "VCINSTALLDIR")) {
                Set-Item -Path "Env:$name" -Value $val
            }
        }
    }
}

$CargoBin = Join-Path $env:CARGO_HOME "bin"
$env:PATH = "$VenvScripts;$CargoBin;$env:PATH"
