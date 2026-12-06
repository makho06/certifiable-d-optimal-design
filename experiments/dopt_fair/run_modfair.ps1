param(
    [string]$InstanceGlob = "",        # default: ..\dopt\instances\mod\*.txt
    [int]$TargetDg = 6,                # groups chosen so each group has ~TargetDg coordinates
    [string]$Ks = "8",                 # cardinalities
    [string]$Grouping = "modes",       # modes | regions
    [double]$TimeLimit = 500,
    [string]$OutCsv = ""
)

# Measure the GREEDY OPTIMALITY GAP on standardized-maximin fair D-optimal across moderate p,d.
# For each instance, groups = round(d / TargetDg) so the per-group dimension d_g ~ TargetDg (the
# driver of the gap). Reports the exact gap when fair_dopt proves optimality (status=Optimal); when
# it times out the gap is a LOWER BOUND (greedy vs the B&B incumbent) -- flagged via status.
# Only needs fair_dopt.exe (no SCIP-SDP).

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path        # dopt_fair
$fair = Join-Path $root "fair_dopt.exe"
if (-not (Test-Path $fair)) { throw "missing $fair (run build.bat)" }
if ([string]::IsNullOrEmpty($InstanceGlob)) {
    $InstanceGlob = Join-Path (Split-Path -Parent $root) "dopt\instances\mod\*.txt"
}
if ([string]::IsNullOrEmpty($OutCsv)) { $OutCsv = Join-Path $root "modfair_gap.csv" }

function GF($lines, $key) {
    $m = $lines | Select-String "(^|\s)$key=([^\s]+)"
    if ($m) { return $m.Matches[0].Groups[2].Value } else { return "" }
}
function HeaderPD($file) {                                     # first non-comment line = "p d"
    foreach ($ln in Get-Content $file) {
        $t = $ln.Trim()
        if ($t -eq "" -or $t.StartsWith("#")) { continue }
        $parts = $t -split "\s+"
        return @([int]$parts[0], [int]$parts[1])
    }
}

$kList = $Ks.Split(",") | ForEach-Object { [int]$_.Trim() }
$files = Get-ChildItem $InstanceGlob | Sort-Object Name
if (-not $files) { throw "no instances matched $InstanceGlob" }

$rows = @()
foreach ($f in $files) {
    $pd = HeaderPD $f.FullName; $p = $pd[0]; $d = $pd[1]
    # for region grouping, group count targets ~TargetDg sensors per region (p), else ~TargetDg modes (d)
    $denom = if ($Grouping -eq "regions") { $p } else { $d }
    $G = [int][Math]::Max(2, [Math]::Round($denom / $TargetDg))
    foreach ($k in $kList) {
        Write-Host "fair $($f.Name) [$Grouping] G=$G k=$k ..."
        $o = & $fair $f.FullName --card $k --groups $G --grouping $Grouping --normalized --greedy --time-limit $TimeLimit 2>&1
        $st = GF $o "status"
        $rows += [pscustomobject]@{
            instance = $f.Name; p = $p; d = $d; grouping = $Grouping; G = $G
            d_g = [Math]::Round($denom / $G, 1); k = $k
            maxmin = GF $o "maxmin"; greedy_maxmin = GF $o "greedy_maxmin"
            greedy_gap_pct = GF $o "greedy_gap_percent"      # vs incumbent; a rigorous LOWER bound on the true gap
            greedy_time = GF $o "greedy_time"
            gap_is_lower_bound = ($st -eq "TimeLimit")          # true => exact opt not proven
            opt_gap_pct = GF $o "opt_gap_percent"              # B&B dual gap: incumbent certified within this of optimal
            nodes = GF $o "nodes"; status = $st; time = GF $o "solve_time_seconds"
        }
    }
}
$rows | Export-Csv -LiteralPath $OutCsv -NoTypeInformation -Encoding UTF8
$rows | Format-Table instance, p, d, G, d_g, k, greedy_gap_pct, gap_is_lower_bound, nodes, status, time `
    -AutoSize | Out-String -Width 220 | Write-Host
Write-Host "Wrote $OutCsv  (greedy_gap_pct is a LOWER bound where gap_is_lower_bound=True)"
