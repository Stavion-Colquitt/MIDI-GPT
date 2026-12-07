# LM 4 prep chain (detached): finish GigaMIDI extraction, then cross-dedupe with Lakh, then tokenize.
# Waits for any running lm4_extract.py first (so two extractors never write the same file), then resumes
# extraction itself (lm4_extract.py skips files that already exist), then dedupe, then prep_lm4.py which
# writes lm4_prep_done.txt. Every stage is resumable.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path; Set-Location $here
$env:PYTHONIOENCODING = 'utf-8'
function Log($m) { "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $m" | Out-File lm4_prep_chain.log -Append }

Log "prep chain start"
$w = 0
while (Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='py.exe'" -ErrorAction SilentlyContinue |
       Where-Object { $_.CommandLine -match 'lm4_extract\.py' }) {
    Start-Sleep 30; $w++
    if ($w -ge 240) { Log "existing lm4_extract still running after 2 h; taking over"; break }
}
Log "no other extractor running (waited $w x 30 s)"

py -3.12 lm4_extract.py --notes-min 1000 2>&1 | Out-File lm4_extract2.log -Encoding utf8
Log "extract exit $LASTEXITCODE"
if (-not (Test-Path lm4_extract_summary.json)) { Log "no extract summary; aborting"; exit 1 }

$n = (Get-ChildItem D:\Datasets\gigamidi_mid -Filter *.mid | Measure-Object).Count
Log "extracted .mid files: $n"

py -3.12 lm4_dedupe.py --workers 6 2>&1 | Out-File lm4_dedupe.log -Encoding utf8
Log "dedupe exit $LASTEXITCODE"
if (-not (Test-Path dedupe_lm4\keep.txt)) { Log "no dedupe keep.txt; aborting"; exit 1 }

py -3.12 prep_lm4.py --workers 6 2>&1 | Out-File prep_lm4.log -Encoding utf8
Log "prep exit $LASTEXITCODE"
if (Test-Path lm4_prep_done.txt) { Log "PREP CHAIN OK, tokens_lm4 ready" } else { Log "PREP CHAIN FAILED: no lm4_prep_done.txt" }
