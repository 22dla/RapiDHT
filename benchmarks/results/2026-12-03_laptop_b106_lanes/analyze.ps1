# B-106 lane-width sweep on the laptop: median real time over rounds per row and width.
# Run from anywhere: powershell -File analyze.ps1 (reads the JSON next to it).
$out = $PSScriptRoot
$widths = 8, 16, 32, 64
function Get-Median([double[]]$v) { $s = $v | Sort-Object; $n = $s.Count; if ($n % 2) { $s[($n - 1) / 2] } else { ($s[$n / 2 - 1] + $s[$n / 2]) / 2 } }
foreach ($t in 4, 12) {
    $data = @{}
    foreach ($f in Get-ChildItem "$out\t$($t)_w*_r*.json") {
        $w = [int]($f.Name -replace '^t\d+_w(\d+)_r\d+\.json$', '$1')
        foreach ($b in (Get-Content $f.FullName -Raw | ConvertFrom-Json).benchmarks) {
            $key = "$($b.name)|$w"
            if (-not $data.ContainsKey($key)) { $data[$key] = New-Object System.Collections.Generic.List[double] }
            $data[$key].Add([double]$b.real_time)
        }
    }
    $names = $data.Keys | ForEach-Object { $_.Split('|')[0] } | Sort-Object -Unique
    "`n=== OMP_NUM_THREADS=$t (median real time, us; ratio to w32; rounds; spread of w32 = (max-min)/median) ==="
    foreach ($n in $names) {
        $m = @{}; foreach ($w in $widths) { $k = "$n|$w"; if ($data.ContainsKey($k)) { $m[$w] = Get-Median $data[$k].ToArray() } }
        $base = $m[32]; $v32 = $data["$n|32"].ToArray()
        $spread = ((($v32 | Measure-Object -Maximum).Maximum - ($v32 | Measure-Object -Minimum).Minimum) / $base)
        $cells = foreach ($w in $widths) { "{0,3}:{1,10:N1} ({2:N2})" -f $w, $m[$w], ($m[$w] / $base) }
        "{0,-34} {1}  n={2} spread32={3:P0}" -f $n, ($cells -join '  '), $v32.Count, $spread
    }
}
