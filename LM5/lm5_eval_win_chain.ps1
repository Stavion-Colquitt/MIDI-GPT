param([string]$V, [string]$Gpu)
# LM 5 base evaluation in the browser Space's regime: whole song inside the 2048-token window (prefix never cropped).
# 40 seeded requests (seed 4242), up to 4 blocks, max 2048 tokens including the prefix, best.pt.
$ErrorActionPreference = "Continue"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = $Gpu
$env:PYTHONUTF8 = "1"
Set-Location C:\Users\stavi\Projects\midi-lm
"[$(Get-Date -Format 'HH:mm:ss')] eval $V win2048 start (gpu $Gpu)" | Out-File -Append logs\lm5_eval_win_chain.log -Encoding utf8
& py -3.12 -u lm5_eval_gen.py --variant $V --ckpt "checkpoints_lm5_${V}_base\best.pt" --n 40 --n-blocks 4 --max-tokens 2048 --device cuda --out-dir "lm5_eval_${V}_win2048" *>> "logs\lm5_eval_${V}_win2048.log"
"[$(Get-Date -Format 'HH:mm:ss')] eval $V win2048 done rc=$LASTEXITCODE" | Out-File -Append logs\lm5_eval_win_chain.log -Encoding utf8
