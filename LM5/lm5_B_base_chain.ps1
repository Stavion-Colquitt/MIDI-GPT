Set-Location C:\Users\stavi\Projects\midi-lm
function Log($m) { Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $m" }
Log "launching B base on GPU 1 (RTX 5070)"
$env:CUDA_DEVICE_ORDER = "PCI_BUS_ID"
$env:CUDA_VISIBLE_DEVICES = "1"
py -3.12 -u train_lm5.py --variant B --size base --data lm5_data\full --micro 8 --steps 50000 --eval-every 1000 --eval-batches 20 --save-every 1000 --ckdir checkpoints_lm5_B_base --log logs\lm5_B_base.log --resume
Log "B base finished rc=$LASTEXITCODE"
if ($LASTEXITCODE -eq 0) { Set-Content -Path checkpoints_lm5_B_base\done.txt -Value "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') B base finished rc=0" }
