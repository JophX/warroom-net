# LISTS (never kills) PC bash/tail/sleep/python processes older than -MinHours (default 2) whose command is a tail -F / tail -f
# or an until/while polling loop: PID, age, target file and its last-modified time.  The operator reviews and kills.
param([double]$MinHours = 2)
$now = Get-Date
$rows = foreach ($p in Get-CimInstance Win32_Process -Filter "Name='bash.exe' or Name='tail.exe' or Name='sleep.exe' or Name='python.exe' or Name='sh.exe' or Name='grep.exe' or Name='sed.exe' or Name='awk.exe' or Name='gawk.exe'") {
    $c = [string]$p.CommandLine
    if (-not $c) { continue }
    # ORPHAN = parent gone (or its pid recycled).  An orphaned tail/grep/sed/awk pipeline can never be read by anyone: listed after 10 min whatever the age (a younger one may be a live process-substitution tail: its parent pid is dead by design)
    # (5 Nov: 17 of them ran 1-2 h under the 2 h limit, and grep.exe was not even looked at).
    $orphan = $false
    $par = Get-CimInstance Win32_Process -Filter "ProcessId=$($p.ParentProcessId)" -ErrorAction SilentlyContinue
    if (-not $par -or $par.CreationDate -gt $p.CreationDate) { $orphan = $true }
    $pipe = $p.Name -match '^(tail|grep|sed|awk|gawk)\.exe$'
    if ($c -notmatch 'tail\s+(-[A-Za-z]*[Ff]|--follow)|\buntil\b|\bwhile\b' -and -not ($orphan -and $pipe)) { continue }
    $age = $now - $p.CreationDate
    if ($age.TotalHours -lt $MinHours -and -not ($orphan -and $pipe -and $age.TotalMinutes -ge 10)) { continue }
    $t = $null; $m = $null
    if ($c -match '(?:[A-Za-z]:[\/]|/[a-z]/|/)[^\s"''|;&)]+\.(?:log|out|txt|err|jsonl|json)') { $t = $Matches[0] }
    if ($t) {
        $w = $t -replace '^/([a-z])/', '$1:/'
        if (Test-Path -LiteralPath $w) { $m = (Get-Item -LiteralPath $w).LastWriteTime.ToString('yyyy-MM-dd HH:mm') } else { $m = 'missing' }
    }
    [pscustomobject]@{ Orphan = $orphan; PID = $p.ProcessId; Name = $p.Name; AgeH = [math]::Round($age.TotalHours, 1); Target = $t; TargetModified = $m; Cmd = $c.Substring(0, [math]::Min(110, $c.Length)) }
}
$rows | Sort-Object AgeH -Descending | Format-Table -AutoSize -Wrap
"$(@($rows).Count) stale watcher(s) listed; nothing was killed."
