# Creates two desktop shortcuts: "Start Llama" and "Stop Llama".
# Run from the folder that holds start-llama.vbs and stop-llama.vbs, or pass -TargetDir.
param(
    [string]$TargetDir
)

$ErrorActionPreference = 'Stop'

if ([string]::IsNullOrWhiteSpace($TargetDir)) {
    if ($PSScriptRoot) {
        $here = $PSScriptRoot
    } elseif ($MyInvocation.MyCommand.Path) {
        $here = Split-Path -Parent $MyInvocation.MyCommand.Path
    } else {
        $here = (Get-Location).Path
    }
} else {
    $here = (Resolve-Path -LiteralPath $TargetDir).Path
}

$required = @('start-llama.vbs', 'stop-llama.vbs', 'start-llama-silent.bat', 'llm-add.py')
$missing = $required | Where-Object { -not (Test-Path -LiteralPath (Join-Path $here $_) -PathType Leaf) }
if ($missing) {
    Write-Error "Missing required file(s) in '$here': $($missing -join ', '). Run this script from the llama tool folder or pass -TargetDir."
    exit 1
}

$desktop = [Environment]::GetFolderPath('Desktop')   # works even if the Desktop is in OneDrive
if ([string]::IsNullOrWhiteSpace($desktop) -or -not (Test-Path -LiteralPath $desktop -PathType Container)) {
    Write-Error "Could not locate the Desktop folder ('$desktop')."
    exit 1
}

$shell = New-Object -ComObject WScript.Shell

function New-Shortcut($name, $vbs, $icon) {
    $vbsPath = Join-Path $here $vbs
    $lnk = $shell.CreateShortcut((Join-Path $desktop "$name.lnk"))
    $lnk.TargetPath       = "$env:SystemRoot\System32\wscript.exe"
    $lnk.Arguments        = '"' + $vbsPath + '"'
    $lnk.WorkingDirectory = $here
    $lnk.IconLocation     = $icon
    $lnk.Save()
    Write-Host "Created: $name -> $vbsPath"
}

# icons come from Windows' built-in icon libraries; change them any time via
# right-click the shortcut > Properties > Change Icon
New-Shortcut "Start Llama" "start-llama.vbs" "$env:SystemRoot\System32\shell32.dll,137"
New-Shortcut "Stop Llama"  "stop-llama.vbs"  "$env:SystemRoot\System32\shell32.dll,131"
