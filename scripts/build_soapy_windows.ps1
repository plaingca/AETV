param([Parameter(Mandatory = $true)][string]$Output)

$ErrorActionPreference = "Stop"
$Output = [System.IO.Path]::GetFullPath($Output)
$Work = Join-Path $Output "build"
$Prefix = Join-Path $Output "install"
New-Item -ItemType Directory -Force -Path $Work, $Prefix | Out-Null

function Invoke-Native([string]$Program, [string[]]$Arguments) {
    # Receive-Job treats native stderr as PowerShell errors, including CMake
    # warnings. Forward diagnostics as text and check the actual exit code.
    & $Program @Arguments 2>&1 | ForEach-Object { $_.ToString() }
    if ($LASTEXITCODE -ne 0) { throw "$Program failed with exit code $LASTEXITCODE" }
}

$Projects = @(
    @{ Name = "SoapySDR"; Revision = "1cf5a539a21414ff509ff7d0eedfc5fa8edb90c6" },
    @{ Name = "SoapyRemote"; Revision = "f920d9bf10f62f67c8e31b7dc25090bc784e5210" }
)
foreach ($Project in $Projects) {
    $Name = $Project.Name
    $Source = Join-Path $Work $Name
    $Build = Join-Path $Work "$Name-build"
    Invoke-Native git @("init", "--quiet", $Source)
    Invoke-Native git @("-C", $Source, "fetch", "--quiet", "--depth=1",
        "https://github.com/pothosware/$Name.git", $Project.Revision)
    Invoke-Native git @("-C", $Source, "checkout", "--quiet", "--detach", "FETCH_HEAD")
    Invoke-Native cmake @("-S", $Source, "-B", $Build, "-A", "x64",
        "-DCMAKE_INSTALL_PREFIX=$Prefix", "-DCMAKE_PREFIX_PATH=$Prefix",
        "-DCMAKE_POLICY_VERSION_MINIMUM=3.5", "-DENABLE_PYTHON=OFF", "-DENABLE_PYTHON3=OFF")
    Invoke-Native cmake @("--build", $Build, "--config", "Release", "--parallel")
    Invoke-Native cmake @("--install", $Build, "--config", "Release")
    Copy-Item -LiteralPath (Join-Path $Source "LICENSE_1_0.txt") -Destination (Join-Path $Output "$Name-LICENSE.txt")
}

foreach ($Name in @("SoapySDR.dll", "remoteSupport.dll")) {
    $Dll = Get-ChildItem -LiteralPath $Prefix -Filter $Name -Recurse -File | Select-Object -First 1
    if (!$Dll) { throw "Missing compiled $Name" }
    Copy-Item -LiteralPath $Dll.FullName -Destination $Output
}
