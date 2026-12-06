param(
    [string]$InstanceGlob = "",            # default: large knap set (mod\*.txt with p<100, d<100)
    [string]$Bfracs       = "0.1,0.2",     # budgets (fraction of total weight)
    [double]$TimeLimit    = 500,
    [string]$OutCsv       = ""
)

# Knapsack heuristic ladder including enum3 on the large synthetic instances (instances\mod, 18 instances,
# beta = 0.1 and 0.2), 500 s limit. enum3 enumerates all seed sets of size <= 3 and completes each greedily;
# its gap, time and whether it completed within the limit are recorded. knap_dopt --greedy runs the B&B first
# (the reference optimum) and then the heuristics, so one case can take up to about twice the limit.
# Writes results\knap_enum3.csv (the (Knap) heuristic comparison, claim C3 of the synthetic experiments).

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$knap = Join-Path $root "dopt_knap\knap_dopt.exe"
if (-not (Test-Path $knap)) { throw "missing $knap (build it first)" }
if ([string]::IsNullOrEmpty($InstanceGlob)) { $InstanceGlob = Join-Path $root "dopt\instances\mod\*.txt" }
if ([string]::IsNullOrEmpty($OutCsv))       { $OutCsv       = Join-Path $root "results\knap_enum3.csv" }
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"

function GF($lines, $key) { $m = $lines | Select-String "(^|\s)$key=([^\s]+)"; if ($m) { $m.Matches[0].Groups[2].Value } else { "" } }
function Pof($n) { if ($n -match '_p(\d+)_') { [int]$Matches[1] } else { 0 } }
function Dof($n) { if ($n -match '_d(\d+)_') { [int]$Matches[1] } else { 0 } }

$insts = @(Get-ChildItem $InstanceGlob | Where-Object {
    ($_.Name -match '_p(\d+)_d(\d+)_') -and ([int]$Matches[1] -lt 100) -and ([int]$Matches[2] -lt 100)
} | Sort-Object Name)
if ($insts.Count -eq 0) { throw "no instances matched $InstanceGlob" }
$bfList = $Bfracs.Split(",") | ForEach-Object { [double]$_.Trim() }
Write-Host "enum3 sweep: $($insts.Count) instances x $($bfList.Count) budgets, TimeLimit=$TimeLimit"

$rows = @()
foreach ($f in $insts) {
    $name = $f.Name
    foreach ($b in $bfList) {
        Write-Host "enum3  $name  bf=$b ..."
        $o = & $knap $f.FullName --budget-frac $b --greedy --time-limit $TimeLimit 2>&1
        $rows += [pscustomobject]@{
            instance = $name; p = (Pof $name); d = (Dof $name); budget_frac = $b
            budget = [Math]::Round([double](GF $o "budget"), 3); logdet = [Math]::Round([double](GF $o "logdet"), 4)
            dopt_status = (GF $o "status"); dopt_time = (GF $o "solve_time_seconds"); opt_gap_pct = (GF $o "opt_gap_percent")
            basic_gap_pct = (GF $o "greedy_basic_gap_percent"); ratio_gap_pct = (GF $o "greedy_ratio_gap_percent")
            modified_gap_pct = (GF $o "greedy_modified_gap_percent"); rounded_gap_pct = (GF $o "rounded_gap_percent")
            enum3_gap_pct = (GF $o "greedy_enum3_gap_percent"); enum3_time = (GF $o "greedy_enum3_time")
            enum3_complete = (GF $o "greedy_enum3_complete")
        }
        $r = $rows[-1]; Write-Host ("  enum3 gap={0}% time={1}s complete={2}" -f $r.enum3_gap_pct, $r.enum3_time, $r.enum3_complete)
    }
}
$rows | Export-Csv -LiteralPath $OutCsv -NoTypeInformation -Encoding UTF8
Write-Host ""
$rows | Format-Table instance, budget_frac, enum3_gap_pct, enum3_time, enum3_complete, dopt_status -AutoSize | Out-String -Width 200 | Write-Host
Write-Host "Wrote $OutCsv"
