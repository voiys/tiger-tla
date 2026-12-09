$ErrorActionPreference = "Stop"

$Repo = "voiys/tiger-tla"
$Version = if ($env:TIGER_TLA_VERSION) { $env:TIGER_TLA_VERSION } else { "latest" }
$InstallDir = if ($env:TIGER_TLA_INSTALL_DIR) {
  $env:TIGER_TLA_INSTALL_DIR
} else {
  Join-Path $env:LOCALAPPDATA "tiger-tla\bin"
}

$Asset = "tiger-tla-x86_64-windows"
$Archive = "$Asset.zip"
$BaseUrl = if ($Version -eq "latest") {
  "https://github.com/$Repo/releases/latest/download"
} else {
  "https://github.com/$Repo/releases/download/$Version"
}

$TmpDir = Join-Path $env:TEMP ("tiger-tla-install-" + [System.Guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Force -Path $TmpDir | Out-Null

try {
  $ArchivePath = Join-Path $TmpDir $Archive
  $SumsPath = Join-Path $TmpDir "SHA256SUMS.txt"

  Write-Host "Downloading $Archive ($Version)..."
  Invoke-WebRequest -Uri "$BaseUrl/$Archive" -OutFile $ArchivePath
  Invoke-WebRequest -Uri "$BaseUrl/SHA256SUMS.txt" -OutFile $SumsPath

  $Expected = $null
  foreach ($line in Get-Content $SumsPath) {
    $parts = $line -split '\s+'
    if ($parts.Length -ge 2 -and $parts[1] -eq $Archive) {
      $Expected = $parts[0].ToLowerInvariant()
      break
    }
  }
  if (-not $Expected) {
    throw "$Archive not found in SHA256SUMS.txt"
  }

  $Actual = (Get-FileHash -Algorithm SHA256 -Path $ArchivePath).Hash.ToLowerInvariant()
  if ($Actual -ne $Expected) {
    throw "SHA-256 mismatch for $Archive (expected $Expected, got $Actual)"
  }
  Write-Host "SHA-256 verified."

  Expand-Archive -Path $ArchivePath -DestinationPath $TmpDir -Force
  $SrcExe = Join-Path $TmpDir "$Asset\ttla.exe"
  if (-not (Test-Path $SrcExe)) {
    $SrcExe = Join-Path $TmpDir "$Asset\tiger-tla.exe"
  }
  if (-not (Test-Path $SrcExe)) {
    throw "ttla.exe not found in $Archive"
  }
  New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
  $Exe = Join-Path $InstallDir "ttla.exe"
  $AliasExe = Join-Path $InstallDir "tiger-tla.exe"
  Copy-Item -Path $SrcExe -Destination $Exe -Force
  Copy-Item -Path $SrcExe -Destination $AliasExe -Force

  $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if (-not $UserPath) { $UserPath = "" }
  if (($UserPath -split ';') -notcontains $InstallDir) {
    $NewPath = if ($UserPath) { "$UserPath;$InstallDir" } else { $InstallDir }
    [Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
    Write-Host "Added $InstallDir to user PATH (open a new terminal to use 'ttla')."
  }

  Write-Host "Installed: $Exe (alias: $AliasExe)"
  & $Exe --version
} finally {
  Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}
