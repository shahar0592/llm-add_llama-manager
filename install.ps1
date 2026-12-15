<#
.SYNOPSIS
    Basic portable installer for the llama-server Windows manager (llm-add).
.DESCRIPTION
    1. Checks for a real Python 3.8+ installation (ignoring Windows 11 Store stubs).
       If Python is missing, offers to install Python 3.12 automatically via winget or python.org.
    2. Creates a clean portable folder layout under a user-chosen root (any drive or USB):
         <Root>\models\       Language models (.gguf)
         <Root>\mmproj\       Vision / audio projectors (.gguf)
         <Root>\mtp\          MTP / draft models (.gguf)
         <Root>\lora\         LoRA adapters (.gguf)
         <Root>\llama\        Any llama.cpp build or fork (e.g. pascallama) containing llama-server.exe
         <Root>\app\          llm-add.py, wrappers, llm-add.cmd, python-exe.txt, config.json, install.log
         <Root>\diagnostics\  Bundles created by `llm-add --diag` / collect-logs.bat
    3. Installs/upgrades required Python packages (questionary>=2.0, gguf), pins sys.executable
       into app\python-exe.txt (with portable PATH fallback), adds app\ to User PATH, and
       optionally creates Desktop shortcuts (skipped automatically over SSH).
#>
param(
    [string]$RootDir,
    [int]$Port = 9931,
    [switch]$SkipPythonInstall,
    [switch]$SkipPip,
    [switch]$SkipPath,
    [switch]$SkipApiKey,
    [switch]$SkipShortcuts,
    [switch]$NonInteractive
)

$ErrorActionPreference = 'Stop'

# Determine source directory containing the extracted package files
if ($PSScriptRoot) {
    $srcDir = $PSScriptRoot
} elseif ($MyInvocation.MyCommand.Path) {
    $srcDir = Split-Path -Parent $MyInvocation.MyCommand.Path
} else {
    $srcDir = (Get-Location).Path
}

$isSsh = [bool]($env:SSH_CONNECTION -or $env:SSH_TTY -or $env:SSH_CLIENT)
$interactive = (-not $NonInteractive) -and ([Environment]::UserInteractive -or $isSsh)

$logBuffer = New-Object System.Collections.Generic.List[string]
$script:logFile = $null

function Write-Log([string]$msg, [string]$level = 'INFO') {
    $stamp = Get-Date -Format 'yyyy-MM-dd HH:mm:ss'
    $line = "[$stamp] [$level] $msg"
    $logBuffer.Add($line)
    if ($script:logFile) {
        try {
            Add-Content -LiteralPath $script:logFile -Value $line -Encoding UTF8
        } catch { }
    }
    if ($level -eq 'ERROR') {
        Write-Host $msg -ForegroundColor Red
    } elseif ($level -eq 'WARN') {
        Write-Host $msg -ForegroundColor Yellow
    } elseif ($level -eq 'OK') {
        Write-Host $msg -ForegroundColor Green
    } else {
        Write-Host $msg
    }
}

function Ask-YesNo([string]$prompt, [bool]$defaultYes = $true) {
    if (-not $interactive) { return $defaultYes }
    $hint = if ($defaultYes) { '[Y/n]' } else { '[y/N]' }
    while ($true) {
        $ans = Read-Host "$prompt $hint"
        if ([string]::IsNullOrWhiteSpace($ans)) { return $defaultYes }
        if ($ans -match '^(y|yes)$') { return $true }
        if ($ans -match '^(n|no)$')  { return $false }
        Write-Host 'Please answer y or n.'
    }
}

function Invoke-Native {
    <#
    .SYNOPSIS
        Safely runs a native command under Windows PowerShell 5.1 without stderr warnings
        triggering a terminating error when $ErrorActionPreference = 'Stop'.
    #>
    param(
        [Parameter(Mandatory = $true)][string]$FilePath,
        [string[]]$ArgumentList = @(),
        [string]$LogPrefix = '',
        [switch]$Quiet
    )
    $prevEap = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $lines = @()
    $rc = 1
    try {
        $rawOut = & $FilePath @ArgumentList 2>&1
        $rc = $LASTEXITCODE
        if ($null -eq $rc) { $rc = 0 }
        foreach ($item in $rawOut) {
            $s = if ($item -is [System.Management.Automation.ErrorRecord]) { $item.ToString() } else { "$item" }
            $lines += $s
            if (-not $Quiet) {
                Write-Log "$LogPrefix$s"
            }
        }
    } catch {
        $lines += $_.Exception.Message
        if (-not $Quiet) {
            Write-Log "$LogPrefix$($_.Exception.Message)" 'WARN'
        }
        $rc = 1
    } finally {
        $ErrorActionPreference = $prevEap
    }
    return [pscustomobject]@{ ExitCode = $rc; Output = $lines }
}

function Refresh-SessionPath {
    $mPath = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $uPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $combined = @($mPath, $uPath) | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    if ($combined.Count -gt 0) {
        $env:Path = ($combined -join ';')
    }
}

function Test-PythonCandidate([string]$exe, [string[]]$prefixArgs = @()) {
    # Skip Microsoft Store App Execution Alias stubs
    if ($exe -match '\\WindowsApps\\python(\d(\.\d+)?)?\.exe$') {
        return $null
    }
    $probeCode = "import sys; assert sys.version_info >= (3, 8); print(sys.executable); print('.'.join(map(str, sys.version_info[:3])))"
    $args = @($prefixArgs) + @('-c', $probeCode)
    $res = Invoke-Native -FilePath $exe -ArgumentList $args -Quiet
    if ($res.ExitCode -eq 0 -and $res.Output.Count -ge 2) {
        $realExe = $res.Output[0].Trim()
        $verStr  = $res.Output[1].Trim()
        if ($realExe -and (Test-Path -LiteralPath $realExe -PathType Leaf) -and ($realExe -notmatch '\\WindowsApps\\')) {
            return [pscustomobject]@{ Exe = $realExe; Version = $verStr }
        }
    }
    return $null
}

function Find-RealPython {
    # 1. Try Windows Python Launcher (py -3) first, then python / python3 on PATH
    $pyLauncher = Get-Command py -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $hit = Test-PythonCandidate $pyLauncher.Source @('-3')
        if ($hit) { return $hit }
    }
    foreach ($cmdName in @('python', 'python3')) {
        foreach ($cmd in (Get-Command $cmdName -All -ErrorAction SilentlyContinue)) {
            if ($cmd.Source) {
                $hit = Test-PythonCandidate $cmd.Source
                if ($hit) { return $hit }
            }
        }
    }
    # 2. Scan standard Windows per-user and system Python install directories (newest first)
    $patterns = @(
        (Join-Path $env:LocalAppData 'Programs\Python\Python3*\python.exe'),
        (Join-Path $env:ProgramFiles 'Python3*\python.exe'),
        'C:\Python3*\python.exe'
    )
    $foundPaths = @()
    foreach ($pat in $patterns) {
        $foundPaths += Get-Item -Path $pat -ErrorAction SilentlyContinue | Sort-Object FullName -Descending
    }
    foreach ($f in $foundPaths) {
        $hit = Test-PythonCandidate $f.FullName
        if ($hit) { return $hit }
    }
    return $null
}

function Install-PythonAuto {
    Write-Log 'Attempting automatic installation of Python 3.12...'

    # Method A: winget (built into Windows 10/11)
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Write-Log 'Found winget -> installing Python.Python.3.12 (user scope)...'
        $wRes = Invoke-Native -FilePath $winget.Source -ArgumentList @(
            'install', '--id', 'Python.Python.3.12', '-e', '--source', 'winget',
            '--scope', 'user', '--accept-package-agreements', '--accept-source-agreements',
            '--disable-interactivity'
        ) -LogPrefix '  winget: '
        Refresh-SessionPath
        $found = Find-RealPython
        if ($found) {
            Write-Log "Python $($found.Version) installed via winget: $($found.Exe)" 'OK'
            return $found
        }
        Write-Log "winget finished (code $($wRes.ExitCode)) but Python was not detected yet; trying official installer..." 'WARN'
    } else {
        Write-Log 'winget not found -> using official python.org installer...'
    }

    # Method B: Direct download from python.org
    $pyUrl = 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe'
    $tmpExe = Join-Path $env:TEMP 'python-3.12.8-amd64-installer.exe'
    Write-Log "Downloading $pyUrl ..."
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($curl) {
            $dl = Invoke-Native -FilePath $curl.Source -ArgumentList @('-L', '--fail', '--retry', '3', '-o', $tmpExe, $pyUrl) -LogPrefix '  curl: '
            if ($dl.ExitCode -ne 0) { throw "curl exit code $($dl.ExitCode)" }
        } else {
            Invoke-WebRequest -Uri $pyUrl -OutFile $tmpExe -UseBasicParsing
        }
        Write-Log 'Running Python 3.12 silent installer (this may take 1-2 minutes)...'
        $proc = Start-Process -FilePath $tmpExe -ArgumentList '/quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_pip=1 SimpleInstall=1' -Wait -PassThru
        if ($proc.ExitCode -ne 0) {
            Write-Log "Python installer exited with code $($proc.ExitCode)." 'WARN'
        }
    } catch {
        Write-Log "Automatic Python download/install failed: $_" 'ERROR'
        return $null
    } finally {
        if (Test-Path -LiteralPath $tmpExe) {
            Remove-Item -LiteralPath $tmpExe -Force -ErrorAction SilentlyContinue
        }
    }

    Refresh-SessionPath
    $found = Find-RealPython
    if ($found) {
        Write-Log "Python $($found.Version) installed successfully: $($found.Exe)" 'OK'
    }
    return $found
}

Write-Host ''
Write-Host '=======================================================' -ForegroundColor Cyan
Write-Host '   llama-server Manager (llm-add) - Basic Installer'     -ForegroundColor Cyan
Write-Host '=======================================================' -ForegroundColor Cyan
Write-Log "Installer started from: $srcDir (SSH=$isSsh, PS=$($PSVersionTable.PSVersion))"

# 1. Verify source package files exist BEFORE touching the filesystem
$payloadFiles = @(
    'llm-add.py',
    'llm-env.bat',
    'start-llama.bat',
    'start-llama-silent.bat',
    'start-llama.vbs',
    'stop-llama.vbs',
    'create-shortcuts.ps1',
    'collect-logs.bat'
)
$missingPayload = $payloadFiles | Where-Object { -not (Test-Path -LiteralPath (Join-Path $srcDir $_) -PathType Leaf) }
if ($missingPayload) {
    Write-Log "Missing package file(s) in '$srcDir': $($missingPayload -join ', ')" 'ERROR'
    exit 1
}

# 2. Check for real Python 3.8+ BEFORE creating folders (auto-install if missing)
Write-Log 'Checking for Python 3.8+ (ignoring Windows Store stub)...'
$pyInfo = Find-RealPython
if (-not $pyInfo) {
    Write-Log 'No working Python 3.8+ installation was found on this machine.' 'WARN'
    if (-not $SkipPythonInstall -and (Ask-YesNo 'Install Python 3.12 automatically now?' $true)) {
        $pyInfo = Install-PythonAuto
    }
}
if (-not $pyInfo) {
    Write-Log 'Python 3.8+ is required. Install Python from https://www.python.org/downloads/ (check "Add Python to PATH") and re-run install.bat.' 'ERROR'
    exit 1
}
$pyExe = $pyInfo.Exe
Write-Log "Python verified: $($pyInfo.Version) ($pyExe)" 'OK'

# 3. Choose root installation directory
if ([string]::IsNullOrWhiteSpace($RootDir)) {
    $defaultRoot = if (Test-Path -LiteralPath 'D:\') { 'D:\local-ai' } else { 'C:\local-ai' }
    if ($interactive) {
        Write-Host ''
        $entered = Read-Host "Main folder for models, llama forks, and tool [$defaultRoot]"
        $RootDir = if ([string]::IsNullOrWhiteSpace($entered)) { $defaultRoot } else { $entered.Trim().Trim('"', "'") }
    } else {
        $RootDir = $defaultRoot
    }
}
$RootDir = $RootDir.Trim().Trim('"', "'")

# Reject Batch-unsafe characters early so llm-env.bat / wrappers never break
if ($RootDir -match '["%^&|<>!]') {
    Write-Log "Install path contains characters unsafe for Windows .bat files (% ^ & | < > ! `" ): $RootDir" 'ERROR'
    exit 1
}

# 4. Create portable folder tree
$subDirs = @('models', 'mmproj', 'mtp', 'lora', 'llama', 'app', 'diagnostics')
try {
    New-Item -ItemType Directory -Path $RootDir -Force | Out-Null
    $RootDir = (Resolve-Path -LiteralPath $RootDir).Path
    foreach ($d in $subDirs) {
        New-Item -ItemType Directory -Path (Join-Path $RootDir $d) -Force | Out-Null
    }
} catch {
    Write-Log "Could not create installation folders under '$RootDir': $_" 'ERROR'
    exit 1
}

$appDir = Join-Path $RootDir 'app'
$script:logFile = Join-Path $appDir 'install.log'
try {
    $banner = "=== install.ps1 run $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ==="
    Add-Content -LiteralPath $script:logFile -Value $banner -Encoding UTF8
    foreach ($ln in $logBuffer) {
        Add-Content -LiteralPath $script:logFile -Value $ln -Encoding UTF8
    }
} catch { }
Write-Log "Root folder ready: $RootDir" 'OK'

# 5. Copy tool files into <Root>\app\ (skip if installing in-place over same folder)
$srcReal = (Resolve-Path -LiteralPath $srcDir).Path
$appReal = (Resolve-Path -LiteralPath $appDir).Path
foreach ($f in $payloadFiles) {
    $s = Join-Path $srcReal $f
    $d = Join-Path $appReal $f
    if ($s.ToLowerInvariant() -ne $d.ToLowerInvariant()) {
        Copy-Item -LiteralPath $s -Destination $d -Force
        Write-Log "Copied $f -> $appDir"
    } else {
        Write-Log "Kept in-place: $f"
    }
}

# 6. Pin verified Python executable in python-exe.txt (used by .bat/.vbs/.cmd with PATH fallback)
$pyPinPath = Join-Path $appDir 'python-exe.txt'
[System.IO.File]::WriteAllText($pyPinPath, "$pyExe`r`n", (New-Object System.Text.UTF8Encoding($false)))
Write-Log "Pinned Python path: $pyPinPath -> $pyExe" 'OK'

# 7. Create global CLI shim: <Root>\app\llm-add.cmd (uses pinned Python with portable fallback)
$cmdShim = Join-Path $appDir 'llm-add.cmd'
$shimContent = @(
    '@echo off',
    'setlocal',
    'set "PYEXE="',
    'if exist "%~dp0python-exe.txt" set /p "PYEXE="<"%~dp0python-exe.txt"',
    'if defined PYEXE if not exist "%PYEXE%" set "PYEXE="',
    'if not defined PYEXE set "PYEXE=python"',
    '"%PYEXE%" "%~dp0llm-add.py" %*',
    'exit /b %ERRORLEVEL%'
) -join "`r`n"
[System.IO.File]::WriteAllText($cmdShim, $shimContent + "`r`n", [System.Text.Encoding]::ASCII)
Write-Log "Created CLI wrapper: $cmdShim" 'OK'

# 8. Initialize config.json (preserving existing config on upgrade; host stays 0.0.0.0 for LAN/Tailscale)
$cfgPath = Join-Path $appDir 'config.json'
if (-not (Test-Path -LiteralPath $cfgPath -PathType Leaf)) {
    $cfgObj = [ordered]@{
        version = 3
        host    = '0.0.0.0'
        port    = $Port
    }
    $cfgJson = ($cfgObj | ConvertTo-Json -Depth 4) + "`r`n"
    [System.IO.File]::WriteAllText($cfgPath, $cfgJson, (New-Object System.Text.UTF8Encoding($false)))
    Write-Log "Created default config.json (listen 0.0.0.0:$Port)" 'OK'
} else {
    Write-Log "Existing config.json preserved: $cfgPath"
}

# 8b. Optional API key setup for remote LAN / Tailscale protection (default: No)
if (-not $SkipApiKey -and $interactive) {
    $hasKey = $false
    try {
        $existingCfg = Get-Content -LiteralPath $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($existingCfg.PSObject.Properties.Name -contains 'api_key' -and -not [string]::IsNullOrWhiteSpace([string]$existingCfg.api_key)) {
            $hasKey = $true
        }
    } catch { }
    if (-not $hasKey) {
        if (Ask-YesNo 'Generate an API key to protect remote LAN / Tailscale access (can also be changed later via llm-add --api-key)?' $false) {
            # -Quiet prevents the raw secret from reaching Write-Log -> $logBuffer -> install.log.
            # The generated key is still shown to the console on success, and a safe confirmation
            # line (with no secret value) is written to the log.
            $akRes = Invoke-Native -FilePath $pyExe -ArgumentList @((Join-Path $appDir 'llm-add.py'), '--api-key', 'generate') -Quiet
            if ($akRes.ExitCode -ne 0) {
                Write-Log 'Could not generate API key automatically. Run later: llm-add --api-key generate' 'WARN'
            } else {
                # Show the generated key to the interactive user only (never logged).
                if ($akRes.Output -and $akRes.Output.Count -gt 0) {
                    foreach ($line in $akRes.Output) {
                        if (-not [string]::IsNullOrEmpty($line)) {
                            Write-Host $line
                        }
                    }
                }
                Write-Log 'API key generated and saved to config.json (key value omitted from install.log).' 'OK'
            }
        }
    } else {
        Write-Log 'Existing API key preserved in config.json.'
    }
}

# 9. Check external tools (curl, nvidia-smi)
$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if ($curlCmd) {
    Write-Log "curl found: $($curlCmd.Source)" 'OK'
} else {
    Write-Log 'curl.exe was not found in PATH (needed for URL downloads).' 'WARN'
}

$nvCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvCmd) {
    $gpuRes = Invoke-Native -FilePath $nvCmd.Source -ArgumentList @('--query-gpu=name,memory.total', '--format=csv,noheader') -Quiet
    if ($gpuRes.ExitCode -eq 0 -and $gpuRes.Output.Count -gt 0) {
        Write-Log "GPU detected: $($gpuRes.Output -join '; ')" 'OK'
    } else {
        Write-Log 'nvidia-smi present but returned no GPU info.' 'WARN'
    }
} else {
    Write-Log 'nvidia-smi not found (OK if CPU/Vulkan/AMD build).' 'WARN'
}

# 10. Check Python dependency versions (questionary>=2.0, gguf with GGUFReader & contents)
$missingSpecs = @()
$qCheck = Invoke-Native -FilePath $pyExe -ArgumentList @(
    '-c',
    "import questionary, importlib.metadata as m; v = tuple(int(x) for x in m.version('questionary').split('.')[:2]); assert v >= (2, 0)"
) -Quiet
if ($qCheck.ExitCode -ne 0) {
    $missingSpecs += 'questionary>=2.0'
}
$gCheck = Invoke-Native -FilePath $pyExe -ArgumentList @(
    '-c',
    "from gguf import GGUFReader, GGUFValueType; from gguf.gguf_reader import ReaderField; assert hasattr(ReaderField, 'contents')"
) -Quiet
if ($gCheck.ExitCode -ne 0) {
    $missingSpecs += 'gguf'
}

if ($missingSpecs.Count -gt 0) {
    Write-Log "Missing or outdated Python package(s): $($missingSpecs -join ', ')" 'WARN'
    if (-not $SkipPip -and (Ask-YesNo "Install/upgrade Python package(s) ($($missingSpecs -join ', ')) now?" $true)) {
        Write-Log "Running: `"$pyExe`" -m pip install --user --upgrade $($missingSpecs -join ' ')"
        $pipRes = Invoke-Native -FilePath $pyExe -ArgumentList (@('-m', 'pip', 'install', '--user', '--upgrade') + $missingSpecs) -LogPrefix '  pip: '
        if ($pipRes.ExitCode -ne 0) {
            Write-Log "pip install exited with code $($pipRes.ExitCode). Retry manually: `"$pyExe`" -m pip install --user --upgrade questionary>=2.0 gguf" 'WARN'
        } else {
            Write-Log 'Python packages installed successfully.' 'OK'
        }
    } else {
        Write-Log "Skipped pip install. Install later with: `"$pyExe`" -m pip install --user --upgrade questionary>=2.0 gguf" 'WARN'
    }
} else {
    Write-Log 'Python packages ready: questionary>=2.0, gguf' 'OK'
}

# 11. Add <Root>\app to User PATH (idempotent)
if (-not $SkipPath) {
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    $parts = @()
    if (-not [string]::IsNullOrWhiteSpace($userPath)) {
        $parts = $userPath.Split(';') | Where-Object { -not [string]::IsNullOrWhiteSpace($_) }
    }
    $normTarget = $appDir.TrimEnd('\').ToLowerInvariant()
    $alreadyInPath = $false
    foreach ($p in $parts) {
        if ($p.Trim().TrimEnd('\').ToLowerInvariant() -eq $normTarget) {
            $alreadyInPath = $true
            break
        }
    }
    if ($alreadyInPath) {
        Write-Log "User PATH already includes: $appDir"
    } elseif (Ask-YesNo "Add '$appDir' to your User PATH so 'llm-add' works from any terminal/SSH?" $true) {
        $newPath = if ([string]::IsNullOrWhiteSpace($userPath)) { $appDir } else { "$userPath;$appDir" }
        [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
        $env:Path = "$env:Path;$appDir"
        Write-Log "Added '$appDir' to User PATH (reopen terminal/SSH to pick it up everywhere)." 'OK'
    } else {
        Write-Log 'Skipped adding to User PATH.'
    }
}

# 12. Optional Desktop shortcuts (auto-skipped over SSH or -SkipShortcuts)
if ($SkipShortcuts -or $isSsh) {
    if ($isSsh) {
        Write-Log 'SSH session detected -> skipping Desktop shortcuts (run create-shortcuts.ps1 locally if needed).'
    }
} elseif (Ask-YesNo 'Create Desktop shortcuts ("Start Llama" and "Stop Llama")?' $true) {
    $scRes = Invoke-Native -FilePath 'powershell' -ArgumentList @(
        '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $appDir 'create-shortcuts.ps1'),
        '-TargetDir', $appDir
    ) -LogPrefix '  shortcut: '
    if ($scRes.ExitCode -ne 0) {
        Write-Log "Could not create shortcuts (exit code $($scRes.ExitCode))." 'WARN'
    }
}

# 13. Post-install self-check (stderr-safe via Invoke-Native)
Write-Host ''
Write-Log 'Running post-install self-check (--show-config):'
$sc = Invoke-Native -FilePath $pyExe -ArgumentList @((Join-Path $appDir 'llm-add.py'), '--show-config') -LogPrefix '  '
if ($sc.ExitCode -ne 0) {
    Write-Log "Self-check returned exit code $($sc.ExitCode)." 'WARN'
}

Write-Host ''
Write-Host '=======================================================' -ForegroundColor Green
Write-Host '   Installation Complete!'                                -ForegroundColor Green
Write-Host '=======================================================' -ForegroundColor Green
Write-Host "  Root folder : $RootDir"
Write-Host "  Llama builds: $(Join-Path $RootDir 'llama')   (drop any llama.cpp / pascallama folder here)"
Write-Host "  Python used : $pyExe"
Write-Host "  Install log : $script:logFile"
Write-Host ''
Write-Host 'Next steps:'
Write-Host '  1. Reopen PowerShell / CMD / SSH so `llm-add` is in PATH.'
Write-Host '  2. Add a llama-server build (official or fork like pascallama):'
Write-Host "       llm-add --server update  (or copy its folder into $(Join-Path $RootDir 'llama'))"
Write-Host '  3. Check builds & tag them:   llm-add --server list   |   llm-add --server tag NAME my-tag'
Write-Host '  4. Add a model or sync:       llm-add "URL"           |   llm-add --sync'
Write-Host '  5. Control server over SSH:   llm-add --server start  |   status  |  restart  |  stop'
Write-Host '  6. Collect logs for support:  llm-add --diag          (or double-click app\collect-logs.bat)'
Write-Host ''
exit 0
