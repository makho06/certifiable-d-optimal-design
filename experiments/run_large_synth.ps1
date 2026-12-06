param(
    [string]$InstanceGlob = "",            # default: dopt\instances\mod\*.txt (p, d = 60-80)
    [string]$Ks           = "8",           # cardinalities for the (Card) variant; k=8 matches the maxmin sweep
    [string]$Bfracs       = "0.1,0.2",     # budgets (fraction of total weight) for the (Knap) variant
    [double]$TimeLimit    = 500,           # per-case B&B cap (s)
    [string]$OutDir       = ""
)

# Our B&B on the large synthetic instances (instances\mod, p = 60-80, d = 60-80; 18 instances), Table 2's large
# block and Figures 1-2:
#   (Card) : doptimal_bnb --card k --zero-cost   (max logdet, |S| = k)
#   (Knap) : knap_dopt    --budget-frac F        (max logdet, sum c_i <= F * total cost), with the heuristic ladder
# Writes results\large_synth_card.csv and large_synth_knap.csv. SCIP-SDP side: run_large_scip.ps1.

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$dopt = Join-Path $root "dopt\doptimal_bnb.exe"
$knap = Join-Path $root "dopt_knap\knap_dopt.exe"
foreach ($e in @($dopt, $knap)) { if (-not (Test-Path $e)) { throw "missing $e (run build.bat first)" } }
if ([string]::IsNullOrEmpty($InstanceGlob)) { $InstanceGlob = Join-Path $root "dopt\instances\mod\*.txt" }
if ([string]::IsNullOrEmpty($OutDir))       { $OutDir       = Join-Path $root "results" }
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"

function GF($lines, $key) {                                    # value after "key="
    $m = $lines | Select-String "(^|\s)$key=([^\s]+)"
    if ($m) { return $m.Matches[0].Groups[2].Value } else { return "" }
}
function PD($name) {                                           # (p,d) parsed from "..._p100_d80_s1.txt"
    $p = if ($name -match '_p(\d+)_') { [int]$Matches[1] } else { 0 }
    $d = if ($name -match '_d(\d+)_') { [int]$Matches[1] } else { 0 }
    return @($p, $d)
}

$insts = @(Get-ChildItem $InstanceGlob -ErrorAction SilentlyContinue | Sort-Object Name | ForEach-Object { $_.FullName })
if ($insts.Count -eq 0) { throw "no instances matched $InstanceGlob" }
$kList  = $Ks.Split(",")     | ForEach-Object { [int]$_.Trim() }
$bfList = $Bfracs.Split(",") | ForEach-Object { [double]$_.Trim() }
Write-Host "large-synth sweep: $($insts.Count) instances, Ks=$Ks Bfracs=$Bfracs TimeLimit=$TimeLimit"

# ===== 1) (Card): max logdet, |S|=k =============================================================
$cardRows = @()
foreach ($f in $insts) {
    $name = Split-Path -Leaf $f; $pd = PD $name
    foreach ($k in $kList) {
        Write-Host "card  $name  k=$k ..."
        try {
            $oe = & $dopt $f --card $k --zero-cost --incremental --time-limit $TimeLimit 2>&1
            $logdet = -[double](GF $oe "objective")
            $og = & $dopt $f --card $k --zero-cost --greedy-only 2>&1
            $glog = [double](GF $og "greedy_logdet")
            $gap = if ($logdet) { [Math]::Round([Math]::Max(0.0, ($logdet - $glog) / $logdet * 100), 3) } else { 0 }
            $cardRows += [pscustomobject]@{
                instance = $name; p = $pd[0]; d = $pd[1]; k = $k
                logdet = [Math]::Round($logdet, 4); nodes = (GF $oe "nodes")
                time = (GF $oe "solve_time_seconds"); status = (GF $oe "status"); opt_gap_pct = (GF $oe "gap_percent")
                greedy_gap_pct = $gap; greedy_time = (GF $og "solve_time_seconds")
            }
        } catch { Write-Host "  ERROR $name k=$k : $($_.Exception.Message)" }
    }
}
$cardCsv = Join-Path $OutDir "large_synth_card.csv"
$cardRows | Export-Csv -LiteralPath $cardCsv -NoTypeInformation -Encoding UTF8
Write-Host "Wrote $cardCsv"

# ===== 2) (Knap): max logdet, sum w_i <= F * total =============================================
$knapRows = @()
foreach ($f in $insts) {
    $name = Split-Path -Leaf $f; $pd = PD $name
    foreach ($bf in $bfList) {
        Write-Host "knap  $name  bf=$bf ..."
        try {
            $o = & $knap $f --budget-frac $bf --greedy --time-limit $TimeLimit 2>&1
            $knapRows += [pscustomobject]@{
                instance = $name; p = $pd[0]; d = $pd[1]; budget_frac = $bf; budget = [Math]::Round([double](GF $o "budget"), 3)
                logdet = [Math]::Round([double](GF $o "logdet"), 4); nodes = (GF $o "nodes")
                time = (GF $o "solve_time_seconds"); status = (GF $o "status"); opt_gap_pct = (GF $o "opt_gap_percent")
                greedy_basic_gap_pct = (GF $o "greedy_basic_gap_percent"); greedy_basic_time = (GF $o "greedy_basic_time")
                greedy_ratio_gap_pct = (GF $o "greedy_ratio_gap_percent"); rounded_gap_pct = (GF $o "rounded_gap_percent")
            }
        } catch { Write-Host "  ERROR $name bf=$bf : $($_.Exception.Message)" }
    }
}
$knapCsv = Join-Path $OutDir "large_synth_knap.csv"
$knapRows | Export-Csv -LiteralPath $knapCsv -NoTypeInformation -Encoding UTF8
Write-Host "Wrote $knapCsv"

Write-Host ""
$cardRows | Format-Table instance, k, logdet, greedy_gap_pct, time, status -AutoSize | Out-String -Width 200 | Write-Host
$knapRows | Format-Table instance, budget_frac, logdet, greedy_basic_gap_pct, time, status -AutoSize | Out-String -Width 200 | Write-Host
Write-Host "Done. CSVs in $OutDir : large_synth_card.csv, large_synth_knap.csv"
