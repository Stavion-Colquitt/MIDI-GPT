param([string]$V, [string]$Gpu)
# Same as lm5_eval_win_chain.ps1 but EOT is never sampled (what the browser Space does): the song stops after 4 blocks or at the 2048-token window.
$ErrorActionPreference = "Continue"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = $Gpu
$env:PYTHONUTF8 = "1"
Set-Location C:\Users\stavi\Projects\midi-lm
"[$(Get-Date -Format 'HH:mm:ss')] eval $V win2048 constrained start (gpu $Gpu)" | Out-File -Append logs\lm5_eval_win_chain.log -Encoding utf8
& py -3.12 -u lm5_eval_gen.py --variant $V --ckpt "checkpoints_lm5_${V}_base\best.pt" --n 40 --n-blocks 4 --max-tokens 2048 --no-eot --no-empty --device cuda --out-dir "lm5_eval_${V}_win2048_constrained" *>> "logs\lm5_eval_${V}_win2048_constrained.log"
"[$(Get-Date -Format 'HH:mm:ss')] eval $V win2048 constrained done rc=$LASTEXITCODE" | Out-File -Append logs\lm5_eval_win_chain.log -Encoding utf8


