# Hive installer for Windows. Installs into %USERPROFILE%\.hive (no admin rights) and adds a `hive` command.
$ErrorActionPreference = "Stop"
$Server = "__SERVER__"
$SrcSha = "__SHA__"
$HomeDir = if ($env:HIVE_HOME) { $env:HIVE_HOME } else { Join-Path $env:USERPROFILE ".hive" }

function Fail($m) { Write-Host "Hive install stopped: $m" -ForegroundColor Red; exit 1 }

$py = $null
foreach ($c in @("py -3.13", "py -3.12", "py -3.11", "py -3.10", "python")) {
  $exe, $arg = $c.Split(" ", 2)
  try { & $exe $arg -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" 2>$null; if ($LASTEXITCODE -eq 0) { $py = $c; break } } catch {}
}
if (-not $py) { Fail "Hive needs Python 3.10 or newer. Get it from https://www.python.org/downloads/ and run this again." }
$exe, $arg = $py.Split(" ", 2)

Write-Host "Installing Hive into $HomeDir"
New-Item -ItemType Directory -Force -Path $HomeDir | Out-Null
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("hive-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
  $tgz = Join-Path $tmp "hive-src.tar.gz"
  Invoke-WebRequest -UseBasicParsing "$Server/dl/hive-src.tar.gz" -OutFile $tgz
  if ((Get-FileHash $tgz -Algorithm SHA256).Hash.ToLower() -ne $SrcSha) { Fail "the download didn't match its published fingerprint; nothing was installed" }
  New-Item -ItemType Directory -Path "$tmp\src" | Out-Null
  tar -xzf $tgz -C "$tmp\src"
  $venvPy = Join-Path $HomeDir "venv\Scripts\python.exe"
  if (-not (Test-Path $venvPy)) { if ($arg) { & $exe $arg -m venv (Join-Path $HomeDir "venv") } else { & $exe -m venv (Join-Path $HomeDir "venv") } }
  Write-Host "Installing (PyTorch is large; the first install can take a few minutes)"
  & $venvPy -m pip install --quiet --upgrade pip | Out-Null
  & $venvPy -m pip install --quiet "$tmp\src\core" "$tmp\src\worker"
  if ($LASTEXITCODE -ne 0) { Fail "pip install failed (see above)" }
  Set-Content -Path (Join-Path $HomeDir "installed_sha") -Value $SrcSha -NoNewline
  $bin = Join-Path $HomeDir "venv\Scripts"
  $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
  if ($userPath -notlike "*$bin*") { [Environment]::SetEnvironmentVariable("Path", "$userPath;$bin", "User") }
  if ($env:HIVE_REF) { & (Join-Path $bin "hive.exe") --ref $env:HIVE_REF --setup-only | Out-Null }
  Write-Host "Hive is installed. Open a new terminal and run:  hive"
  Write-Host "It opens a control panel in your browser where you choose how much of your computer to share."
} finally { Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue }
