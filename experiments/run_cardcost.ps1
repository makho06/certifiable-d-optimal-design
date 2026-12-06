param(
    [double]$CostMult  = 2.0,              # effective cost-scale = 0.5 (baked-in) * CostMult; 2.0 -> 1.0
    [double]$TimeLimit = 500,
    [string]$OutCsv    = ""
)

# (Cost): max_S logdet M(S) - sum_{i in S} c_i  subject to  |S| <= k, on the small and large synthetic instances
# (Tables 1-2, Figures 1-2). Our B&B only: the determinant-root MISDP cannot carry the additive cost term. The
# instance files store cost = 0.5 x singleton gain, so --CostMult 2 gives an effective cost scale of 1.
# Writes results\cardcost.csv (optimum, greedy gap; brute-force check where p <= 24).

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$dopt = Join-Path $root "dopt\doptimal_bnb.exe"
if (-not (Test-Path $dopt)) { throw "missing $dopt (run build.bat first)" }
$inst = Join-Path $root "dopt\instances"
if ([string]::IsNullOrEmpty($OutCsv)) { $OutCsv = Join-Path $root "results\cardcost.csv" }
New-Item -ItemType Directory -Force -Path (Split-Path $OutCsv) | Out-Null
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"

function GF($lines, $key) { $m = $lines | Select-String "(^|\s)$key=([^\s]+)"; if ($m) { $m.Matches[0].Groups[2].Value } else { "" } }
function Pof($n) { if ($n -match '_p(\d+)_') { [int]$Matches[1] } else { 0 } }
function Dof($n) { if ($n -match '_d(\d+)') { [int]$Matches[1] } else { 0 } }

# instance groups = the paper's instance set, with the k values used for (Card) in each group
$groups = @(
  @{ name="small"; ks=@(4,6,8); files=@(
      "small\iid_p18_d8_s1.txt","small\lowrank_p18_d8_s1.txt","small\clustered_p18_d8_s1.txt",
      "small\spatial_p18_d8_s1.txt","small\iid_p20_d10_s1.txt","small\spatial_p20_d10_s1.txt",
      "medium\iid_p30_d12_s1.txt") | ForEach-Object { Join-Path $inst $_ } },
  @{ name="large"; ks=@(8); files=@(Get-ChildItem (Join-Path $inst "mod\*.txt") | Where-Object {
      ($_.Name -match '_p(\d+)_d(\d+)_') -and ([int]$Matches[1] -lt 100) -and ([int]$Matches[2] -lt 100)
    } | Sort-Object Name | ForEach-Object { $_.FullName }) }
)

$rows = @()
foreach ($g in $groups) {
  foreach ($f in $g.files) {
    if (-not (Test-Path $f)) { Write-Host "skip (missing) $f"; continue }
    $name = Split-Path -Leaf $f; $p = Pof $name; $d = Dof $name
    foreach ($k in $g.ks) {
      Write-Host "$($g.name)  $name  k=$k  cost-mult=$CostMult ..."
      $bargs = @($f, "--card", $k, "--cost-mult", $CostMult, "--incremental", "--time-limit", $TimeLimit)
      if ($p -le 24) { $bargs += "--brute" }                        # validate where brute is feasible
      $ob = & $dopt @bargs 2>&1
      $optObj = [double](GF $ob "objective"); $optVal = -$optObj    # value = logdet - cost
      $sz = if ($ob | Select-String "size=(\d+)") { ($ob | Select-String "size=(\d+)").Matches[0].Groups[1].Value } else { "" }
      $valid = ""
      if ($ob | Select-String "brute_force_objective") {
        $bo = [double](GF $ob "brute_force_objective"); $valid = if ([Math]::Abs($bo - $optObj) -le 1e-6) { "PASS" } else { "FAIL" }
      }
      $og = & $dopt $f --card $k --cost-mult $CostMult --greedy-only 2>&1
      $grVal = -[double](GF $og "objective")
      $gsz = if ($og | Select-String "size=(\d+)") { ($og | Select-String "size=(\d+)").Matches[0].Groups[1].Value } else { "" }
      $gap = if ($optVal -gt 1e-9) { [Math]::Round([Math]::Max(0.0, ($optVal - $grVal) / $optVal * 100), 3) } else { 0 }
      $rows += [pscustomobject]@{
        group = $g.name; instance = $name; p = $p; d = $d; k = $k; cost_mult = $CostMult
        opt_value = [Math]::Round($optVal, 4); opt_size = $sz; status = (GF $ob "status")
        nodes = (GF $ob "nodes"); dopt_time = (GF $ob "solve_time_seconds"); opt_gap_pct = (GF $ob "gap_percent")
        greedy_value = [Math]::Round($grVal, 4); greedy_size = $gsz; greedy_gap_pct = $gap; validity = $valid
      }
      $r = $rows[-1]; Write-Host ("  opt {0} (size {1}, {2}) | greedy gap {3}%  {4}" -f $r.opt_value, $r.opt_size, $r.status, $r.greedy_gap_pct, $r.validity)
    }
  }
}
$rows | Export-Csv -LiteralPath $OutCsv -NoTypeInformation -Encoding UTF8
Write-Host ""
$rows | Format-Table group, instance, k, opt_value, opt_size, greedy_gap_pct, status, validity -AutoSize | Out-String -Width 200 | Write-Host
Write-Host "Wrote $OutCsv  (cost_mult=$CostMult => effective cost-scale $([Math]::Round(0.5*$CostMult,2)))"
