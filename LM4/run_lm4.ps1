# LM 4 runner. GPU selector: 0 = RTX 4060 (default), 1 = RTX 5070. Override with -Gpu 1.
# (2026-12-05 17:20: swapped from the 5070 to the 4060 on request.)
# Fresh start:  .\run_lm4.ps1 -Epochs 3
# Resume:       .\run_lm4.ps1 -Resume
# Pause:        create pause_lm4.flag in this folder (train_lm4.py saves at the end of the step and exits)
param([double]$Epochs = 3, [switch]$Resume, [int]$Gpu = 0)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path; Set-Location $here
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'; $env:CUDA_VISIBLE_DEVICES = "$Gpu"; $env:PYTHONIOENCODING = 'utf-8'
$env:LM4_TOKENS = 'D:\Datasets\lakh\tokens_lm4'
"$(Get-Date) run_lm4 Epochs=$Epochs Resume=$Resume" | Out-File run_lm4.log -Append
if (-not $Resume) {
    $waited = 0
    while (-not (Test-Path lm4_prep_done.txt)) {
        Start-Sleep 60; $waited += 1
        if ($waited -ge 720) { "$(Get-Date) no lm4_prep_done.txt after 12 h; stopping" | Out-File run_lm4.log -Append; exit 1 }
    }
    "$(Get-Date) lm4_prep_done.txt found after $waited min" | Out-File run_lm4.log -Append
}
if ($Resume) {
    py -3.12 train_lm4.py --resume --epochs $Epochs 1> train_lm4.log 2> train_lm4.err
} else {
    py -3.12 train_lm4.py --epochs $Epochs 1> train_lm4.log 2> train_lm4.err
}
"$(Get-Date) train_lm4.py exit code $LASTEXITCODE" | Out-File run_lm4.log -Append
"finished $(Get-Date)" | Out-File train_lm4_done.txt
