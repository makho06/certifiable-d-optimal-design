# SCIP-SDP: set the environment variable SCIPSDP_HOME to the folder holding SCIP-SDP-main\build,
# scip-prebuilt\scipoptsuite-10.0.2-win-x64, mosek\mosek\11.2 and openblas, or pass the paths as parameters.
param(
    [double]$TimeLimit = 500,              # per-case cap (s); SCIP-SDP is expected to hit this
    [string]$OutDir    = "",
    [string]$Scipsdp     = "$env:SCIPSDP_HOME\SCIP-SDP-main\build\bin\scipsdp.exe",
    [string]$ScipBin     = "$env:SCIPSDP_HOME\scip-prebuilt\scipoptsuite-10.0.2-win-x64\bin",
    [string]$MosekBin    = "$env:SCIPSDP_HOME\mosek\mosek\11.2\tools\platform\win64x86\bin",
    [string]$OpenblasBin = "$env:SCIPSDP_HOME\openblas\bin",
    [string]$Tmp         = "$env:SCIPSDP_HOME\_large_only.cbf"
)

# SCIP-SDP on the large synthetic instances (instances\mod, p = 60-80, d = 60-80; 18 instances), the comparator
# side of Table 2's large block. Our B&B results for the same runs come from run_large_synth.ps1 and
# dopt_fair\run_modfair.ps1, whose CSVs this script reads to use the same budgets and group counts.
#   (Card)    k=8        : dopt2cbf -> det-root CBF                       -> logdet = d*log(-primal)
#   (Knap)    bf 0.1,0.2 : knap2cbf -> det-root CBF + knapsack row        -> logdet = d*log(-primal)
#   (Maximin) modes,k=8  : fair2cbf -> G det-root blocks + tau epigraph   -> efficiency = -primal
# Writes results\card_scip.csv, knap_scip.csv, maxmin_scip.csv.

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([string]::IsNullOrEmpty($OutDir)) { $OutDir = Join-Path $root "results" }
$cardGen = Join-Path $root "dopt\scipsdp\dopt2cbf.exe"
$knapGen = Join-Path $root "dopt_knap\knap2cbf.exe"
$fairGen = Join-Path $root "dopt_fair\fair2cbf.exe"
$knapCsv = Join-Path $OutDir "large_synth_knap.csv"
$mmCsv   = Join-Path $OutDir "modfair_modes.csv"
foreach ($e in @($cardGen, $knapGen, $fairGen, $Scipsdp)) { if (-not (Test-Path $e)) { throw "missing $e" } }
foreach ($c in @($knapCsv, $mmCsv)) { if (-not (Test-Path $c)) { throw "missing $c (run the ours-only sweeps first)" } }
$env:PATH = "$ScipBin;$MosekBin;$OpenblasBin;$env:PATH"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"

function GLine($lines, $pat) { $m = $lines | Select-String $pat; if ($m) { $m.Matches[0].Groups[1].Value } else { "" } }
function Dof($name)  { if ($name -match '_d(\d+)_') { [int]$Matches[1] } else { 0 } }
function Pof($name)  { if ($name -match '_p(\d+)_') { [int]$Matches[1] } else { 0 } }

# solve one CBF with SCIP-SDP; return the raw primal bound + nodes/time/solved (caller maps to objective)
function SolveCbf($cbf) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    $o = & $Scipsdp -c "set timing clocktype 2" -c "read $cbf" -c "set limits time $TimeLimit" -c "optimize" -c "quit" 2>&1
    $sw.Stop()
    return [pscustomobject]@{
        pb     = [double](GLine $o "Primal Bound\s*:\s*([-0-9.eE+]+)")
        nodes  = GLine $o "Solving Nodes\s*:\s*([0-9]+)"
        time   = [Math]::Round($sw.Elapsed.TotalSeconds, 3)
        solved = $null -ne ($o | Select-String "problem is solved")
    }
}

$modDir = Join-Path $root "dopt\instances\mod"
$insts = @(Get-ChildItem (Join-Path $modDir "*.txt") | Where-Object {
    ($_.Name -match '_p(\d+)_d(\d+)_') -and ([int]$Matches[1] -lt 100) -and ([int]$Matches[2] -lt 100)
} | Sort-Object Name | ForEach-Object { $_.FullName })
if ($insts.Count -eq 0) { throw "no instances matched under $modDir" }
Write-Host "SCIP-SDP-only: $($insts.Count) instances (p<100, d<100), TimeLimit=$TimeLimit"

# ===== (Card) k=8 =================================================================================
$k = 8
$cardRows = @()
foreach ($f in $insts) {
    $name = Split-Path -Leaf $f; $d = Dof $name
    Write-Host "card-scip  $name  k=$k ..."
    & $cardGen $f $k $Tmp 2>&1 | Out-Null
    $r = SolveCbf $Tmp
    $logdet = if ($r.pb -lt 0) { [Math]::Round($d * [Math]::Log(-$r.pb), 4) } else { [double]::NaN }
    $cardRows += [pscustomobject]@{
        instance = $name; p = (Pof $name); d = $d; k = $k
        logdet_scipsdp = $logdet; scipsdp_nodes = $r.nodes; scipsdp_time = $r.time; scipsdp_solved = $r.solved
    }
}
$cardOut = Join-Path $OutDir "card_scip.csv"
$cardRows | Export-Csv -LiteralPath $cardOut -NoTypeInformation -Encoding UTF8
Write-Host "Wrote $cardOut"

# ===== (Knap) bf 0.1, 0.2 -- budgets read from large_synth_knap.csv ==============================
$knapRows = @()
$knapData = Import-Csv $knapCsv | Where-Object { ([int]$_.p -lt 100) -and ([int]$_.d -lt 100) }
foreach ($row in $knapData) {
    $f = Join-Path $modDir $row.instance
    if (-not (Test-Path $f)) { Write-Host "skip (missing) $($row.instance)"; continue }
    $d = [int]$row.d; $B = [double]$row.budget
    Write-Host "knap-scip  $($row.instance)  bf=$($row.budget_frac) B=$B ..."
    & $knapGen $f $B $Tmp 2>&1 | Out-Null
    $r = SolveCbf $Tmp
    $logdet = if ($r.pb -lt 0) { [Math]::Round($d * [Math]::Log(-$r.pb), 4) } else { [double]::NaN }
    $knapRows += [pscustomobject]@{
        instance = $row.instance; p = $row.p; d = $d; budget_frac = $row.budget_frac; budget = $row.budget
        logdet_scipsdp = $logdet; scipsdp_nodes = $r.nodes; scipsdp_time = $r.time; scipsdp_solved = $r.solved
    }
}
$knapOut = Join-Path $OutDir "knap_scip.csv"
$knapRows | Export-Csv -LiteralPath $knapOut -NoTypeInformation -Encoding UTF8
Write-Host "Wrote $knapOut"

# ===== (Maximin) modes, k=8 -- group count G read from modfair_modes.csv =========================
# det-root maxmin MISDP: G blocks of size ~d_g + a tau epigraph; SCIP objective tau = efficiency.
$mmRows = @()
$mmData = Import-Csv $mmCsv | Where-Object { ([int]$_.p -lt 100) -and ([int]$_.d -lt 100) }
foreach ($row in $mmData) {
    $f = Join-Path $modDir $row.instance
    if (-not (Test-Path $f)) { Write-Host "skip (missing) $($row.instance)"; continue }
    $d = [int]$row.d; $G = [int]$row.G; $kk = [int]$row.k; $grp = $row.grouping
    Write-Host "maxmin-scip  $($row.instance)  G=$G k=$kk $grp ..."
    & $fairGen $f $kk $G $grp $Tmp 2>&1 | Out-Null
    $r = SolveCbf $Tmp
    $eff = if ($r.pb -lt 0) { [Math]::Round(-$r.pb, 4) } else { [double]::NaN }
    $mmRows += [pscustomobject]@{
        instance = $row.instance; p = $row.p; d = $d; G = $G; k = $kk; grouping = $grp
        eff_scipsdp = $eff; scipsdp_nodes = $r.nodes; scipsdp_time = $r.time; scipsdp_solved = $r.solved
    }
}
$mmOut = Join-Path $OutDir "maxmin_scip.csv"
$mmRows | Export-Csv -LiteralPath $mmOut -NoTypeInformation -Encoding UTF8
Write-Host "Wrote $mmOut"

Write-Host ""
$cardRows | Format-Table instance, k, logdet_scipsdp, scipsdp_time, scipsdp_solved -AutoSize | Out-String -Width 200 | Write-Host
$knapRows | Format-Table instance, budget_frac, logdet_scipsdp, scipsdp_time, scipsdp_solved -AutoSize | Out-String -Width 200 | Write-Host
$mmRows   | Format-Table instance, G, eff_scipsdp, scipsdp_time, scipsdp_solved -AutoSize | Out-String -Width 200 | Write-Host
Write-Host "Done. SCIP-SDP results: $cardOut , $knapOut , $mmOut  (join onto large_synth_card/knap + modfair_modes)."
