Set-Location C:\Users\stavi\Projects\midi-lm
function Log($m) { Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }
Log "waiting for full prep"
while ($true) {
  $t = Get-Content logs\lm5_prep_full.log -Tail 3 -ErrorAction SilentlyContinue | Out-String
  if ($t -match 'full prep done rc=(\d+)') { $rc = [int]$Matches[1]; break }
  Start-Sleep 60
}
if ($rc -ne 0 -or -not (Test-Path lm5_data\full\A\meta.json)) { Log "prep failed (rc=$rc), not launching"; exit 1 }
Log "prep done, launching A base on GPU 0"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "0"
py -3.12 -u train_lm5.py --variant A --size base --data lm5_data\full --micro 8 --steps 50000 --eval-every 1000 --eval-batches 20 --save-every 1000 --ckdir checkpoints_lm5_A_base --log logs\lm5_A_base.log --resume
Log "A base finished rc=$LASTEXITCODE"